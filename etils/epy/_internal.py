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

"""`etils` internal utils."""

from __future__ import annotations

import builtins
from collections.abc import Callable, Iterator, Mapping, Sequence
import contextlib
import functools
import gc
import os
import sys
import threading
from typing import Any, Protocol, TypeGuard, TypeVar, cast

from etils.epy import reraise_utils

_FnT = TypeVar('_FnT')
_DISPATCHER_MARKER = 'etils.epy._ImportDispatcher'
_GLOBAL_STATE_ATTR = '_etils_epy_import_override_state'


class ImportFn(Protocol):
  """Callable matching positional `builtins.__import__` invocation.

  Parameters are positional-only so hooks using `globals_`/`locals_` (such as
  `lazy_imports_utils._lazy_import`) satisfy this protocol while
  `_ImportDispatcher.__call__` absorbs keyword arguments and normalizes
  `fromlist` to `tuple[str, ...]` for callers.
  """

  def __call__(
      self,
      name: str,
      globals: Mapping[str, Any] | None = None,  # pylint: disable=redefined-builtin
      locals: Mapping[str, Any] | None = None,  # pylint: disable=redefined-builtin
      fromlist: tuple[str, ...] = (),
      level: int = 0,
      /,
  ) -> Any:
    ...


class _BuiltinImportFn(Protocol):
  """Callable matching `builtins.__import__`, including keyword arguments."""

  def __call__(
      self,
      name: str,
      globals: Mapping[str, Any] | None = None,  # pylint: disable=redefined-builtin
      locals: Mapping[str, Any] | None = None,  # pylint: disable=redefined-builtin
      fromlist: Sequence[str] | None = (),
      level: int = 0,
  ) -> Any:
    ...


class _OverrideEntry:
  """Single active `override_import()` entry on a thread's stack.

  Uses identity equality (`object.__eq__`) so removing an entry never matches
  another context wrapping an equal callable or `None`.

  Attributes:
    import_fn: Replacement `__import__` callable for this context, or `None` to
      bypass interception on the current thread and delegate to the underlying
      import function.
    dispatcher: The `_ImportDispatcher` layer that owns this entry.
  """

  __slots__ = ('import_fn', 'dispatcher')

  def __init__(
      self,
      import_fn: ImportFn | None,
      dispatcher: _ImportDispatcher,
  ):
    self.import_fn: ImportFn | None = import_fn
    self.dispatcher: _ImportDispatcher = dispatcher


class _ImportOverrideState(threading.local):
  """Per-thread stack of active `override_import()` entries."""

  def __init__(self):
    super().__init__()
    self.stack: list[_OverrideEntry] = []


class _GlobalImportState:
  """Process-wide import override state preserved across module reloads.

  Attributes:
    thread_state: Per-thread stack storage for active overrides.
    lock: Reentrant lock synchronizing dispatcher installation, teardown, and
      fork transitions.
    active_dispatchers: Currently active `_ImportDispatcher` layers tracked so
      forked children can prune entries from dead sibling threads.
    collecting_thread: Thread currently running cyclic GC, if any.
    gc_callbacks: Adjacent GC guards shared by all active import overrides.
    atfork_registered: Whether POSIX `os.register_at_fork` hooks have already
      been registered for this state instance.
  """

  __slots__ = (
      'thread_state',
      'lock',
      'active_dispatchers',
      'collecting_thread',
      'gc_callbacks',
      'atfork_registered',
  )

  def __init__(self):
    self.thread_state: _ImportOverrideState = _ImportOverrideState()
    self.lock = threading.RLock()
    self.active_dispatchers: set[_ImportDispatcher] = set()
    self.collecting_thread: int | None = None
    # CPython walks gc.callbacks by live index. If a preceding observer
    # unregisters itself, the first slot is skipped. Both calls are idempotent.
    self.gc_callbacks = (self._track_gc,) * 2
    self.atfork_registered: bool = False

  def _track_gc(self, phase: str, _: Any) -> None:
    self.collecting_thread = threading.get_ident() if phase == 'start' else None

  def retire(self, dispatcher: _ImportDispatcher) -> None:
    self.active_dispatchers.discard(dispatcher)
    if self.active_dispatchers:
      return
    self.collecting_thread = None
    # Avoid invoking other callbacks' __eq__ under the dispatcher lock.
    index = len(gc.callbacks)
    while index:
      index -= 1
      if gc.callbacks[index] is self.gc_callbacks[0]:
        del gc.callbacks[index]


class _ImportDispatcher:
  """Ref-counted, thread-scoped `builtins.__import__` dispatcher layer.

  Each instance wraps the `builtins.__import__` hook active when it was
  installed rather than sharing a single global count, so an external patcher
  (such as `mock.patch`) replacing `builtins.__import__` mid-block is preserved
  and any nested or concurrent `override_import()` installs a fresh layer over
  that external hook. Implemented as a plain class without class annotations so
  `functools.wraps(builtins.__import__)` and `typing.get_type_hints()` see
  `__name__`/`__qualname__` without exposing private type aliases.

  Attributes:
    original_import: The `builtins.__import__` value replaced by this layer.
    entries: Active `_OverrideEntry` instances currently backed by this layer.
    active: Whether this layer is still live; cleared when `entries` becomes
      empty so a detached dispatcher restored later by an out-of-order external
      hook stops intercepting and self-unwraps.
    state: The `_GlobalImportState` owning this layer's thread stacks and lock.
  """

  __slots__ = (
      'original_import',
      'entries',
      'active',
      'state',
      '__name__',
      # Avoid leaking an instance `__dict__` under `functools.wraps()`.
      '__qualname__',  # pylint: disable=class-variable-slots-conflict
      '__weakref__',
  )

  _etils_import_dispatcher = _DISPATCHER_MARKER

  def __init__(
      self,
      original_import: _BuiltinImportFn,
      state: _GlobalImportState,
  ):
    self.original_import: _BuiltinImportFn = original_import
    self.entries: set[_OverrideEntry] = set()
    self.active: bool = True
    self.state: _GlobalImportState = state
    self.__name__: str = '__import__'
    self.__qualname__: str = '__import__'

  def __call__(
      self,
      name: str,
      globals: Mapping[str, Any] | None = None,  # pylint: disable=redefined-builtin
      locals: Mapping[str, Any] | None = None,  # pylint: disable=redefined-builtin
      fromlist: Sequence[str] | None = (),
      level: int = 0,
  ) -> Any:
    if not self.active:
      # An external hook that outlived this layer restored a detached
      # dispatcher onto `builtins.__import__`. Check before locking so a
      # permanently captured retired dispatcher incurs no lock overhead, then
      # unwrap back to the underlying hook if still installed.
      if builtins.__import__ is self:
        with self.state.lock:
          if builtins.__import__ is self:
            builtins.__import__ = self.original_import
      return self.original_import(name, globals, locals, fromlist, level)

    stack = self.state.thread_state.stack
    # Check `if stack:` first to avoid exception overhead on the non-active
    # sibling-thread hot path, while keeping `try`/`except IndexError` for the
    # lock-free TOCTOU window if a generator holding `override_import()` is
    # closed from another thread between the check and indexing.
    if stack:
      try:
        entry = stack[-1]
      except IndexError:
        return self.original_import(name, globals, locals, fromlist, level)
      # Only fire entries owned by this dispatcher layer: if an external hook
      # replaced `builtins.__import__` above an older layer and another thread
      # installed this newer layer over that hook, fall through to
      # `self.original_import` (the external hook) instead of bypassing it.
      if entry.dispatcher is self and entry.import_fn is not None:
        if not fromlist:
          override_fromlist: tuple[str, ...] = ()
        elif isinstance(fromlist, tuple):
          override_fromlist = fromlist
        else:
          override_fromlist = tuple(fromlist)
        return entry.import_fn(name, globals, locals, override_fromlist, level)
    return self.original_import(name, globals, locals, fromlist, level)


def _is_dispatcher(import_fn: Any) -> TypeGuard[_ImportDispatcher]:
  """Checks exact dispatcher type across reloads without probing mocks."""
  # Inspect `type(import_fn)` rather than `isinstance(...)` or instance
  # attributes so a mock created with
  # `mock.patch.object(builtins, '__import__', autospec=True)` while a
  # dispatcher is active is not mistaken for a real `_ImportDispatcher`, while
  # still recognizing dispatchers created before a module reload.
  import_type = type(import_fn)
  return (
      import_type is _ImportDispatcher
      or import_type.__dict__.get('_etils_import_dispatcher')
      == _DISPATCHER_MARKER
  )


def _unwrap_inactive_dispatchers(import_fn: Any) -> Any:
  """Returns the first live import hook beneath retired dispatchers."""
  while _is_dispatcher(import_fn) and not import_fn.active:
    import_fn = import_fn.original_import
  return import_fn


def _get_or_create_global_state() -> _GlobalImportState:
  """Returns the process-wide import override state anchored on `sys`."""
  # Anchor on `sys.__dict__` (not cleared by `importlib.reload`,
  # `ecolab.clear_cached_modules`, or `ReloadMode.UPDATE_INPLACE`) so reloads
  # share one lock, one thread-local stack, and one `os.register_at_fork` hook.
  state = sys.__dict__.get(_GLOBAL_STATE_ATTR)
  if state is None:
    state = sys.__dict__.setdefault(_GLOBAL_STATE_ATTR, _GlobalImportState())
  return cast(_GlobalImportState, state)


_GLOBAL_STATE: _GlobalImportState = _get_or_create_global_state()


def is_import_during_gc() -> bool:
  """Whether this import is running on the thread collecting cyclic garbage."""
  return _GLOBAL_STATE.collecting_thread == threading.get_ident()


def _register_at_fork(state: _GlobalImportState) -> None:
  """Registers POSIX fork handlers once per global import state."""
  if not hasattr(os, 'register_at_fork'):
    return
  with state.lock:
    if state.atfork_registered:
      return
    state.atfork_registered = True

    def _before_fork() -> None:
      state.lock.acquire()

    def _after_fork_in_parent() -> None:
      state.lock.release()

    def _after_fork_in_child() -> None:
      # `_before_fork()` acquired `state.lock` on the forking thread and
      # `_after_fork_in_parent()` does not run in the child. Reset to a fresh
      # unlocked `RLock` to clear that inherited ownership (and any reentrant
      # recursion depth) so threads spawned in the child cannot deadlock.
      state.lock = threading.RLock()
      # Only the forking thread survives `os.fork()`. Prune entries owned by
      # dead sibling threads and retire/unwrap dispatchers with no surviving
      # entries.
      surviving_entries = set(state.thread_state.stack)
      for dispatcher in list(state.active_dispatchers):
        dispatcher.entries.intersection_update(surviving_entries)
        if not dispatcher.entries:
          dispatcher.active = False
          state.retire(dispatcher)
      builtins.__import__ = _unwrap_inactive_dispatchers(builtins.__import__)

    os.register_at_fork(
        before=_before_fork,
        after_in_parent=_after_fork_in_parent,
        after_in_child=_after_fork_in_child,
    )


_register_at_fork(_GLOBAL_STATE)


@contextlib.contextmanager
def override_import(import_fn: ImportFn | None) -> Iterator[None]:
  """Thread-locally overrides `builtins.__import__` for the calling thread.

  Args:
    import_fn: Replacement `__import__` callable for the calling thread, or
      `None` to temporarily bypass any outer `override_import()` on the calling
      thread and delegate to the underlying `builtins.__import__`.

  Yields:
    None
  """
  state = _GLOBAL_STATE
  # Capture the entering thread's stack and pre-allocate objects outside
  # `state.lock`: (1) if a generator suspended here is closed from another
  # thread, `finally` must unwind the entering thread's stack, and (2) avoiding
  # GC-tracked allocations while holding `state.lock` prevents reentrant cyclic
  # GC finalizers from deadlocking or racing mid-transition.
  thread_stack = state.thread_state.stack
  fresh_dispatcher = _ImportDispatcher(
      original_import=builtins.__import__,
      state=state,
  )
  entry = _OverrideEntry(import_fn=import_fn, dispatcher=fresh_dispatcher)
  fresh_dispatcher.entries.add(entry)
  dispatcher: _ImportDispatcher | None = None
  current_import: Any = None
  underlying: Any = None
  try:
    with state.lock:
      while True:
        current_import = builtins.__import__
        if (
            _is_dispatcher(current_import)
            and current_import.active
            and current_import.state is state
        ):
          entry.dispatcher = current_import
          dispatcher = current_import
          dispatcher.entries.add(entry)
          # Re-verify after `_is_dispatcher` and `entries.add` in case a signal
          # handler mutated `builtins.__import__` or retired this layer.
          if builtins.__import__ is not dispatcher or not dispatcher.active:
            dispatcher.entries.discard(entry)
            if not dispatcher.entries:
              dispatcher.active = False
              state.retire(dispatcher)
              if builtins.__import__ is dispatcher:
                builtins.__import__ = dispatcher.original_import
            dispatcher = None
            entry.dispatcher = fresh_dispatcher
            continue
          thread_stack.append(entry)
          break
        # Unwrap any retired detached dispatcher(s) left behind by an
        # out-of-order external hook. Keep the `while` loop in a helper rather
        # than directly inside `with state.lock:` so CPython's exception table
        # stays contiguous and async interrupts cannot skip `RLock.__exit__`.
        underlying = _unwrap_inactive_dispatchers(current_import)
        # Re-verify with no Python calls between this check and installing
        # `fresh_dispatcher` so an async signal cannot be clobbered.
        if builtins.__import__ is not current_import:
          continue
        fresh_dispatcher.original_import = underlying
        dispatcher = fresh_dispatcher
        builtins.__import__ = dispatcher
        # A callback per scope could skip a GC phase when a sibling exits
        # while Python is iterating the live gc.callbacks list.
        if not state.active_dispatchers:
          gc.callbacks.extend(state.gc_callbacks)
        state.active_dispatchers.add(dispatcher)
        thread_stack.append(entry)
        break
    # Drop references to unused candidates and unwrapped hooks before yielding
    # so transient `builtins.__import__` values are not retained across `yield`.
    del fresh_dispatcher, current_import, underlying
    yield
  finally:
    if dispatcher is not None:
      with state.lock:
        # `list.remove` uses identity equality (`_OverrideEntry` inherits
        # `object.__eq__`) in a single C scan, avoiding `IndexError` if a
        # reentrant callback shrinks `thread_stack` and tolerating an async
        # `BaseException` that interrupted entry before `append`.
        try:
          thread_stack.remove(entry)
        except ValueError:
          pass
        dispatcher.entries.discard(entry)
        if not dispatcher.entries:
          dispatcher.active = False
          state.retire(dispatcher)
          # Only restore if this dispatcher is still installed so exiting does
          # not clobber an external `builtins.__import__` hook installed while
          # this block was open.
          if builtins.__import__ is dispatcher:
            builtins.__import__ = dispatcher.original_import


@contextlib.contextmanager
def check_missing_deps() -> Iterator[None]:
  """Raise a better error message in case of `ImportError`.

  Usage:

  ```python
  from etils.epy import _internal

  with _internal.check_missing_deps():
    # pylint: disable=g-import-not-at-top
    import xyz
    # pylint: enable=g-import-not-at-top
  ```

  Yields:
    None
  """
  try:
    yield
  except ImportError as e:
    reraise_utils.reraise(
        e,
        suffix=(
            '\nEach etils sub-modules require deps to be installed separately '
            '(e.g. `from etils import ecolab` -> `pip install etils[ecolab]`)'
        ),
    )


def unwrap_on_reload(fn: _FnT) -> _FnT:
  """Unwrap the function to support colab module reload."""
  return getattr(fn, '__original_fn__', fn)


def wraps_with_reload(fn: Callable[..., Any]) -> Callable[[_FnT], _FnT]:
  """Wrap the function to support colab module reload."""

  def decorator(fn_to_wrap):
    fn_to_wrap = functools.wraps(fn)(fn_to_wrap)
    fn_to_wrap.__original_fn__ = fn  # pyrefly: ignore[missing-attribute]
    return fn_to_wrap

  return cast(Callable[[_FnT], _FnT], decorator)
