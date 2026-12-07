# Copyright 2026 The etils Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Lazy import utils."""

# Forked from TFDS

# TODO(epot): Could try to unify with
# - etils/ecolab/lazy_utils.py
# - kauldron/konfig/fake_import_utils.py
# - visu3d/utils/py_utils.py

from __future__ import annotations

import builtins
import collections
from collections.abc import Callable, Iterator, Mapping, Sequence
import contextlib
import dataclasses
import functools
import importlib
import inspect
import sys
import threading
import types
from typing import Any, ContextManager

from etils.epy import reraise_utils
from etils.epy.adhoc_utils import curr_args


_ErrorCallback = Callable[[Exception], None]
_SuccessCallback = Callable[[str], None]
# Eagerly resolve this import since it's needed in setattr.
_getattr_static = inspect.getattr_static

# Store a lock per module to avoid problems with multiple threads trying to
# import the same module at the same time.
_LOCK_PER_MODULE = collections.defaultdict(threading.Lock)

_BUILTIN_IMPORT = builtins.__import__
_IMPORT_LOCK = threading.RLock()
_ACTIVE_COUNT = 0
_ORIGINAL_IMPORT: Callable[..., Any] | None = None
_THREAD_STATE = threading.local()


@dataclasses.dataclass(frozen=True, slots=True)
class _LazyImportContext:
  """Per-scope callbacks for an active `lazy_imports()` context."""

  error_callback: str | _ErrorCallback | None
  success_callback: _SuccessCallback | None


def _get_thread_stack() -> list[_LazyImportContext]:
  stack = getattr(_THREAD_STATE, "stack", None)
  if stack is None:
    stack = []
    _THREAD_STATE.stack = stack
  return stack


@dataclasses.dataclass(kw_only=True)
class LazyModule:
  """Module loaded lazily during first call."""

  module_name: str
  adhoc_kwargs: dict[str, Any] | None
  error_callback: str | _ErrorCallback | None
  success_callback: _SuccessCallback | None
  _submodules: dict[str, LazyModule] = dataclasses.field(default_factory=dict)
  _initialized: bool = dataclasses.field(default=False, init=False)

  def __post_init__(self):
    if self.adhoc_kwargs is not None:
      self.adhoc_kwargs = dict(self.adhoc_kwargs)
      # Whe the lazy import is triggered, do not reload modules, nor trigger a
      # full build.
      self.adhoc_kwargs.pop("reload", None)
      self.adhoc_kwargs.pop("build_targets", None)
      self.adhoc_kwargs.pop("reload_workspace", None)
      self.adhoc_kwargs.pop("cell_autoreload", None)
      self.adhoc_kwargs.pop("restrict_reload", None)
    self._initialized = True

  @functools.cached_property
  def _module(self) -> types.ModuleType:
    """Resolve the module."""
    # Try to import the module, eventually replaying the adhoc scope
    with self._maybe_adhoc():
      try:
        # When multiple threads try to import the same module, make sure only
        # one of them is importing it at the same time.
        with _LOCK_PER_MODULE[self.module_name]:
          module = importlib.import_module(self.module_name)
      except ImportError as e:
        if self.error_callback is not None:
          if isinstance(self.error_callback, str):
            reraise_utils.reraise(e, suffix=f"\n{self.error_callback}")
          else:
            self.error_callback(e)
        raise
      except AttributeError as e:
        # If `self._module` raises an `AttributeError`, this will trigger
        # `self.__getattr__('_module')`, triggering an infinite recursion.
        # To avoid this, we re-raise the `AttributeError` as an `ImportError`.
        raise ImportError(f"Error importing {self.module_name}: {e!r}") from e
    if self.success_callback is not None:
      self.success_callback(self.module_name)
    return module

  def _maybe_adhoc(self) -> ContextManager[None]:
    """Recreate the adhoc import context used during the original import."""
    if self.adhoc_kwargs is None or self.module_name in sys.modules:
      adhoc = contextlib.nullcontext()
    else:
      # If the lazy-import is resolved from within an adhoc, keep the adhoc.
      # Is it the right thing to do ?
      if curr_args.get_curr_adhoc_kwargs() is not None:
        adhoc = contextlib.nullcontext()
      else:
        adhoc = curr_args.replay_adhoc_ctx(
            **self.adhoc_kwargs,
            collapse_prefix=f"Lazy-import {self.module_name!r}: ",
        )

    return adhoc

  def __getattr__(self, name: str) -> Any:
    if name in self._submodules:
      # known submodule accessed. Do not trigger import
      return self._submodules[name]
    else:
      return getattr(self._module, name)

  def __setattr__(self, name: str, value: Any) -> None:
    # Avoid regular `__getattr__` path during initialization.
    if _getattr_static(self, "_initialized"):
      # Trigger import first to overwrite the old attribute if it exists.
      setattr(self._module, name, value)
    else:
      super().__setattr__(name, value)

  def __delattr__(self, name: str):
    if name in self._submodules:
      del self._submodules[name]
    # Always delete from underlying module so that lazy import doesn't replace
    # a deleted attribute.
    delattr(self._module, name)


def _register_submodule(module: LazyModule, name: str) -> LazyModule:
  child_module = LazyModule(
      module_name=f"{module.module_name}.{name}",
      adhoc_kwargs=module.adhoc_kwargs,
      error_callback=module.error_callback,
      success_callback=module.success_callback,
  )
  module._submodules[name] = child_module  # pylint: disable=protected-access
  return child_module


def _restore_original_import_if_idle() -> None:
  """Restores `builtins.__import__` when no `lazy_imports()` scope is active."""
  global _ORIGINAL_IMPORT
  if _ACTIVE_COUNT == 0:
    orig_import = _ORIGINAL_IMPORT
    if builtins.__import__ is _dispatch_import and orig_import is not None:
      builtins.__import__ = orig_import
    _ORIGINAL_IMPORT = None


def _increment_active_count(count_incremented: list[bool]) -> None:
  """Increments `_ACTIVE_COUNT` and records ownership without unwinding gaps."""
  global _ACTIVE_COUNT
  prev_count = _ACTIVE_COUNT
  try:
    _ACTIVE_COUNT += 1
    count_incremented[0] = True
  except BaseException:
    if _ACTIVE_COUNT > prev_count:
      _ACTIVE_COUNT = prev_count
    count_incremented[0] = False
    raise


def _dispatch_import(  # pylint: disable=redefined-builtin
    name: str,
    globals: Mapping[str, object] | None = None,
    locals: Mapping[str, object] | None = None,
    fromlist: Sequence[str] | None = (),
    level: int = 0,
) -> Any:
  """Per-thread dispatcher installed on `builtins.__import__`."""
  stack: list[_LazyImportContext] | None = getattr(_THREAD_STATE, "stack", None)
  if stack:
    ctx = stack[-1]
    fromlist_tuple = (
        fromlist if isinstance(fromlist, tuple) else tuple(fromlist or ())
    )
    return _lazy_import(
        name,
        globals,
        locals,
        fromlist_tuple,
        level,
        error_callback=ctx.error_callback,
        success_callback=ctx.success_callback,
    )
  orig_import = _ORIGINAL_IMPORT
  if orig_import is None or orig_import is _dispatch_import:
    # `_restore_original_import_if_idle()` restores `builtins.__import__`
    # before clearing `_ORIGINAL_IMPORT = None`, while a concurrent 0 -> 1
    # enter sets `_ORIGINAL_IMPORT` before installing `_dispatch_import`.
    for _ in range(3):
      current_import = builtins.__import__
      if current_import is not _dispatch_import:
        orig_import = current_import
        break
      orig_import = _ORIGINAL_IMPORT
      if orig_import is not None and orig_import is not _dispatch_import:
        break
    else:
      orig_import = _BUILTIN_IMPORT
  return orig_import(name, globals, locals, fromlist, level)


@contextlib.contextmanager
def lazy_imports(
    *,
    error_callback: str | _ErrorCallback | None = None,
    success_callback: _SuccessCallback | None = None,
) -> Iterator[None]:
  """Context Manager which lazy loads packages.

  Their import is not executed immediately, but is postponed to the first
  call of one of their attributes.

  Limitation:

  - You can only lazy load modules (`from x import y` will not work if `y` is a
    constant or a function or a class).

  Usage:

  ```python
  with epy.lazy_imports():
    import tensorflow as tf

  with epy.lazy_imports(success_callback=check_tf_version):
    import tensorflow as tf
  ```

  When using type annotations, make sure to also use
  `from __future__ import annotations`, otherwise the lazy-import will be
  triggered at import time when used in typing annotations:

  ```pthon
  with epy.lazy_imports():
    import tensorflow as tf

  # !!! Resolve the lazy-import when `__future__.annotations` isn't present
  def get_dataset() -> tf.data.Dataset:
  ```

  This support `ecolab.adhoc` imports: When the lazy-import is resolved,
  the original `ecolab.adhoc` context is re-created to import the lazy module.

  Args:
    error_callback: A additional message to append to the `ImportError` if the
      import fails. Can also be a `Callable[[Exception], None]`. The exception
      is passed as an arg, so user can use `epy.reraise(e, 'Additional
      message')`.
    success_callback: a callback to trigger when an import succeeds. The
      callback is passed the name of the imported module as an arg.

  Yields:
    None
  """
  # Need to mock `__import__` (instead of `sys.meta_path`, as we do not want
  # to modify the `sys.modules` cache in any way)
  global _ACTIVE_COUNT, _ORIGINAL_IMPORT
  stack = _get_thread_stack()
  ctx = _LazyImportContext(
      error_callback=error_callback,
      success_callback=success_callback,
  )
  initial_stack_len = len(stack)
  count_incremented = [False]
  # Acquire _IMPORT_LOCK only for enter/exit state transitions; never hold it
  # across `yield` or actual imports to avoid AB-BA deadlocks with Python's
  # import lock. Wrap enter + yield in a single try/finally so any BaseException
  # (including between lock exit and yield) unwinds cleanly.
  try:
    with _IMPORT_LOCK:
      if _ACTIVE_COUNT == 0:
        current_import = builtins.__import__
        if current_import is not _dispatch_import:
          _ORIGINAL_IMPORT = current_import
          builtins.__import__ = _dispatch_import
        elif _ORIGINAL_IMPORT is None:
          _ORIGINAL_IMPORT = _BUILTIN_IMPORT
      _increment_active_count(count_incremented)
      stack.append(ctx)
    yield
  finally:
    with _IMPORT_LOCK:
      if len(stack) > initial_stack_len:
        stack.pop()
      if count_incremented[0]:
        _ACTIVE_COUNT -= 1
      _restore_original_import_if_idle()
    # If a BaseException interrupted the enter `with _IMPORT_LOCK:` exit line
    # before __exit__ ran, RLock avoids deadlocking above and this drops the
    # leftover acquisition.
    try:
      _IMPORT_LOCK.release()
    except RuntimeError:
      pass


def _lazy_import(
    name: str,
    globals_=None,
    locals_=None,
    fromlist: tuple[str, ...] = (),
    level: int = 0,
    *,
    error_callback: str | _ErrorCallback | None,
    success_callback: _SuccessCallback | None,
):
  """Mock of `builtins.__import__`."""
  del globals_, locals_  # Unused

  if level:
    raise ValueError(f"Relative import statements not supported ({name}).")

  root_name, *parts = name.split(".")
  root = LazyModule(
      module_name=root_name,
      adhoc_kwargs=curr_args.get_curr_adhoc_kwargs(),
      error_callback=error_callback,
      success_callback=success_callback,
  )

  # Extract inner-most module
  child = root
  for name in parts:
    child = _register_submodule(child, name)

  if fromlist:
    # from x.y.z import a, b

    for fl in fromlist:
      _register_submodule(child, fl)

    return child  # return the inner-most module (`x.y.z`)
  else:
    # import x.y.z
    # import x.y.z as z
    return root  # return the top-level module (`x`)
