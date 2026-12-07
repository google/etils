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

"""Tests."""

import builtins
from collections.abc import Callable, Iterator
import contextlib
import importlib
import pathlib
import sys
import threading
import types
from typing import Any
from unittest import mock

from etils import ecolab
from etils import epy
from etils.epy import lazy_imports_utils
import pytest


_THREAD_TIMEOUT_S = 10.0


@pytest.fixture(autouse=True)
def _clear_cache():
  # Reset the cache for each test
  ecolab.clear_cached_modules('tensorflow_datasets')


def _assert_lazy(obj: object) -> None:
  """Asserts that `obj` is a `LazyModule` and not a real module."""
  assert not isinstance(obj, types.ModuleType)
  assert isinstance(obj, lazy_imports_utils.LazyModule)


def _assert_eager_module(obj: object) -> None:
  """Asserts that `obj` is a real module and not a `LazyModule`."""
  assert not isinstance(obj, lazy_imports_utils.LazyModule)
  assert isinstance(obj, types.ModuleType)


def _assert_eager_callable(obj: object) -> None:
  """Asserts that `obj` is a real callable and not a `LazyModule`."""
  assert not isinstance(obj, lazy_imports_utils.LazyModule)
  assert callable(obj)


def _run_threads(*targets: Callable[[], None]) -> None:
  """Runs target callables on concurrent threads and propagates failures."""
  errors: list[Exception] = []
  errors_lock = threading.Lock()

  def _run(target: Callable[[], None]) -> None:
    try:
      target()
    except Exception as exc:  # pylint: disable=broad-except
      with errors_lock:
        errors.append(exc)

  threads = [
      threading.Thread(target=_run, args=(target,), daemon=True)
      for target in targets
  ]
  for thread in threads:
    thread.start()
  for thread in threads:
    thread.join(timeout=_THREAD_TIMEOUT_S)
    assert not thread.is_alive(), 'Worker thread timed out (possible deadlock)'
  if errors:
    raise errors[0]


@contextlib.contextmanager
def _temp_package(
    tmp_path: pathlib.Path, pkg_name: str, files: dict[str, str]
) -> Iterator[None]:
  """Creates a temporary importable package and cleans up sys state."""
  pkg_dir = tmp_path / pkg_name
  pkg_dir.mkdir(parents=True, exist_ok=True)
  for rel_path, content in files.items():
    (pkg_dir / rel_path).write_text(content, encoding='utf-8')
  importlib.invalidate_caches()
  tmp_dir = str(tmp_path)
  sys.path.insert(0, tmp_dir)
  try:
    yield
  finally:
    if tmp_dir in sys.path:
      sys.path.remove(tmp_dir)
    for mod_name in list(sys.modules):
      if mod_name == pkg_name or mod_name.startswith(f'{pkg_name}.'):
        sys.modules.pop(mod_name, None)
    importlib.invalidate_caches()


def _run_with_triggered_original_import(
    on_sibling_import: Callable[[], None],
) -> None:
  """Runs a sibling import that triggers `on_sibling_import` once."""
  orig_import = builtins.__import__
  triggered = False
  trigger_lock = threading.Lock()
  completed = threading.Event()

  def wrapped_import(
      name: str,
      globals_=None,
      locals_=None,
      fromlist=(),
      level: int = 0,
  ):
    nonlocal triggered
    should_trigger = False
    if name == 'math':
      with trigger_lock:
        if not triggered:
          triggered = True
          should_trigger = True
    if should_trigger:
      on_sibling_import()
      completed.set()
    return orig_import(name, globals_, locals_, fromlist, level)

  with mock.patch('builtins.__import__', side_effect=wrapped_import):
    lazy_entered = threading.Event()
    sibling_done = threading.Event()

    def lazy_worker() -> None:
      with epy.lazy_imports():
        lazy_entered.set()
        assert sibling_done.wait(timeout=_THREAD_TIMEOUT_S)

    def sibling_worker() -> None:
      assert lazy_entered.wait(timeout=_THREAD_TIMEOUT_S)
      try:
        import math as real_math  # pylint: disable=g-import-not-at-top

        _assert_eager_module(real_math)
      finally:
        sibling_done.set()

    _run_threads(lazy_worker, sibling_worker)
    assert completed.is_set()

  assert builtins.__import__ is orig_import


def test_nested_import():
  assert 'tensorflow_datasets' not in sys.modules
  with epy.lazy_imports():
    import tensorflow_datasets.core  # pylint: disable=g-import-not-at-top
  assert 'tensorflow_datasets' not in sys.modules
  _ = tensorflow_datasets.core.features
  assert 'tensorflow_datasets' in sys.modules


def test_nested_import_as():
  assert 'tensorflow_datasets' not in sys.modules
  with epy.lazy_imports():
    import tensorflow_datasets.core as new_core  # pylint: disable=g-import-not-at-top
  assert 'tensorflow_datasets' not in sys.modules
  _ = new_core.features
  assert 'tensorflow_datasets' in sys.modules


def test_nested_import_from():
  assert 'tensorflow_datasets' not in sys.modules
  with epy.lazy_imports():
    from tensorflow_datasets import core  # pylint: disable=g-import-not-at-top
  assert 'tensorflow_datasets' not in sys.modules
  _ = core.features
  assert 'tensorflow_datasets' in sys.modules


def test_import_with_alias():
  assert 'tensorflow_datasets' not in sys.modules
  with epy.lazy_imports():
    import tensorflow_datasets as tfds  # pylint: disable=g-import-not-at-top
  assert 'tensorflow_datasets' not in sys.modules
  _ = tfds.features
  assert 'tensorflow_datasets' in sys.modules


def test_setattr():
  assert 'tensorflow_datasets' not in sys.modules
  with epy.lazy_imports():
    import tensorflow_datasets as tfds  # pylint: disable=g-import-not-at-top
  assert 'tensorflow_datasets' not in sys.modules
  tfds.features = 'foo'  # pyrefly: ignore[bad-assignment]
  assert 'tensorflow_datasets' in sys.modules
  assert tfds.features == 'foo'


def test_delattr():
  assert 'tensorflow_datasets' not in sys.modules
  with epy.lazy_imports():
    import tensorflow_datasets as tfds  # pylint: disable=g-import-not-at-top
  assert 'tensorflow_datasets' not in sys.modules
  del tfds.features
  assert 'tensorflow_datasets' in sys.modules
  with pytest.raises(AttributeError):
    _ = tfds.features


def test_delattr_submodule():
  assert 'tensorflow_datasets' not in sys.modules
  with epy.lazy_imports():
    import tensorflow_datasets.core  # pylint: disable=g-import-not-at-top
  assert 'tensorflow_datasets' not in sys.modules
  del tensorflow_datasets.core
  with pytest.raises(AttributeError):
    _ = tensorflow_datasets.core


def test_error_callback():
  success_callback = mock.MagicMock()
  error_callback = mock.MagicMock()
  with epy.lazy_imports(
      error_callback=error_callback, success_callback=success_callback
  ):
    import doesnotexist  # pylint: disable=g-import-not-at-top,unused-import  # pyrefly: ignore[missing-import]
  error_callback.assert_not_called()
  success_callback.assert_not_called()
  try:
    _ = doesnotexist.features
  except ImportError:
    pass
  error_callback.assert_called_once()
  success_callback.assert_not_called()


def test_success_callback():
  success_callback = mock.MagicMock()
  error_callback = mock.MagicMock()
  with epy.lazy_imports(
      error_callback=error_callback, success_callback=success_callback
  ):
    from tensorflow_datasets import core  # pylint: disable=g-import-not-at-top
  error_callback.assert_not_called()
  success_callback.assert_not_called()
  _ = core.features
  error_callback.assert_not_called()
  success_callback.assert_called_once_with('tensorflow_datasets.core')


def test_import_fail():
  assert 'tensorflow_datasets' not in sys.modules
  with mock.patch(
      'importlib.import_module', side_effect=AttributeError('no attribute')
  ):
    with epy.lazy_imports():
      import tensorflow_datasets as tfds  # pylint: disable=g-import-not-at-top

    with pytest.raises(ImportError, match='no attribute'):
      _ = tfds.features


def test_sibling_thread_isolation(tmp_path: pathlib.Path):
  orig_import = builtins.__import__
  pkg_name = '_lazy_imports_test_relpkg'
  files = {
      '__init__.py': '',
      'helper.py': 'VALUE = 42\n',
      'caller.py': 'from . import helper\n',
      'lazy_only.py': 'LAZY_VALUE = 99\n',
  }
  lazy_entered = threading.Event()
  sibling_done = threading.Event()

  def lazy_worker() -> None:
    with epy.lazy_imports():
      lazy_entered.set()
      assert sibling_done.wait(timeout=_THREAD_TIMEOUT_S)
      lazy_mod: Any = builtins.__import__(
          f'{pkg_name}.lazy_only', fromlist=('lazy_only',)
      )
      _assert_lazy(lazy_mod)
      assert f'{pkg_name}.lazy_only' not in sys.modules
    assert f'{pkg_name}.lazy_only' not in sys.modules
    assert lazy_mod.LAZY_VALUE == 99
    assert f'{pkg_name}.lazy_only' in sys.modules

  def sibling_worker() -> None:
    assert lazy_entered.wait(timeout=_THREAD_TIMEOUT_S)
    try:
      import json  # pylint: disable=g-import-not-at-top
      from math import log  # pylint: disable=g-import-not-at-top,g-importing-member

      rel_caller: Any = builtins.__import__(
          f'{pkg_name}.caller', fromlist=('caller',)
      )
      _assert_eager_module(json)
      _assert_eager_callable(log)
      assert log(1.0) == 0.0
      _assert_eager_module(rel_caller)
      _assert_eager_module(rel_caller.helper)
      assert rel_caller.helper.VALUE == 42
    finally:
      sibling_done.set()

  with _temp_package(tmp_path, pkg_name, files):
    _run_threads(lazy_worker, sibling_worker)
  assert builtins.__import__ is orig_import


def test_staggered_enter_exit_order():
  orig_import = builtins.__import__
  a_entered = threading.Event()
  b_entered = threading.Event()
  a_exited = threading.Event()
  b_exited = threading.Event()

  def worker_a() -> None:
    try:
      with epy.lazy_imports():
        a_entered.set()
        assert b_entered.wait(timeout=_THREAD_TIMEOUT_S)
        import json as lazy_json  # pylint: disable=g-import-not-at-top

        _assert_lazy(lazy_json)
    finally:
      a_exited.set()
    assert b_exited.wait(timeout=_THREAD_TIMEOUT_S)
    import collections as eager_collections  # pylint: disable=g-import-not-at-top

    _assert_eager_module(eager_collections)

  def worker_b() -> None:
    assert a_entered.wait(timeout=_THREAD_TIMEOUT_S)
    try:
      with epy.lazy_imports():
        b_entered.set()
        assert a_exited.wait(timeout=_THREAD_TIMEOUT_S)
        import math as lazy_math  # pylint: disable=g-import-not-at-top

        _assert_lazy(lazy_math)
        assert lazy_math.sqrt(9) == 3.0
    finally:
      b_exited.set()
    import itertools as eager_itertools  # pylint: disable=g-import-not-at-top

    _assert_eager_module(eager_itertools)

  _run_threads(worker_a, worker_b)
  assert builtins.__import__ is orig_import


def test_nested_lazy_imports_distinct_callbacks():
  orig_import = builtins.__import__
  ok1 = mock.MagicMock()
  err1 = mock.MagicMock()
  ok2 = mock.MagicMock()
  err2 = mock.MagicMock()

  with epy.lazy_imports(error_callback=err1, success_callback=ok1):
    import json as m_outer_before  # pylint: disable=g-import-not-at-top

    missing_before: Any = builtins.__import__('doesnotexist_outer_before')
    with epy.lazy_imports(error_callback=err2, success_callback=ok2):
      assert builtins.__import__ is not orig_import
      import math as m_inner  # pylint: disable=g-import-not-at-top

      missing_inner: Any = builtins.__import__('doesnotexist_inner')
    assert builtins.__import__ is not orig_import
    import collections as m_outer_after  # pylint: disable=g-import-not-at-top

    missing_after: Any = builtins.__import__('doesnotexist_outer_after')

  assert builtins.__import__ is orig_import
  ok1.assert_not_called()
  ok2.assert_not_called()
  err1.assert_not_called()
  err2.assert_not_called()

  _ = m_outer_before.loads
  ok1.assert_called_once_with('json')
  ok2.assert_not_called()

  _ = m_inner.sqrt
  ok2.assert_called_once_with('math')
  ok1.assert_called_once_with('json')

  _ = m_outer_after.Counter
  assert ok1.call_args_list == [mock.call('json'), mock.call('collections')]
  ok2.assert_called_once_with('math')

  with pytest.raises(ImportError):
    _ = missing_before.attr
  err1.assert_called_once()
  err2.assert_not_called()

  with pytest.raises(ImportError):
    _ = missing_inner.attr
  err2.assert_called_once()
  err1.assert_called_once()

  with pytest.raises(ImportError):
    _ = missing_after.attr
  assert err1.call_count == 2
  err2.assert_called_once()


def test_nested_lazy_imports_inner_exception_unwinding():
  orig_import = builtins.__import__
  ok1 = mock.MagicMock()
  err1 = mock.MagicMock()
  ok2 = mock.MagicMock()
  err2 = mock.MagicMock()

  with epy.lazy_imports(error_callback=err1, success_callback=ok1):
    with pytest.raises(RuntimeError, match='inner boom'):
      with epy.lazy_imports(error_callback=err2, success_callback=ok2):
        raise RuntimeError('inner boom')
    assert builtins.__import__ is not orig_import
    import json as m_after_exc  # pylint: disable=g-import-not-at-top

    missing_after_exc: Any = builtins.__import__('doesnotexist_after_exc')

  assert builtins.__import__ is orig_import
  _ = m_after_exc.loads
  ok1.assert_called_once_with('json')
  ok2.assert_not_called()

  with pytest.raises(ImportError):
    _ = missing_after_exc.attr
  err1.assert_called_once()
  err2.assert_not_called()


def test_exception_restores_state_single_and_multi_thread():
  orig_import = builtins.__import__

  with pytest.raises(ValueError, match='single boom'):
    with epy.lazy_imports():
      assert builtins.__import__ is not orig_import
      raise ValueError('single boom')

  assert builtins.__import__ is orig_import
  import json as eager_after_single  # pylint: disable=g-import-not-at-top

  _assert_eager_module(eager_after_single)

  b_entered = threading.Event()
  a_failed = threading.Event()

  def worker_a() -> None:
    try:
      try:
        with epy.lazy_imports():
          assert b_entered.wait(timeout=_THREAD_TIMEOUT_S)
          raise RuntimeError('worker a boom')
      except RuntimeError:
        import collections as eager_a  # pylint: disable=g-import-not-at-top

        _assert_eager_module(eager_a)
      else:
        raise AssertionError('Expected RuntimeError in worker_a')
    finally:
      a_failed.set()

  def worker_b() -> None:
    try:
      with epy.lazy_imports():
        b_entered.set()
        assert a_failed.wait(timeout=_THREAD_TIMEOUT_S)
        import math as lazy_b  # pylint: disable=g-import-not-at-top

        _assert_lazy(lazy_b)
        raise RuntimeError('worker b boom')
    except RuntimeError:
      import itertools as eager_b  # pylint: disable=g-import-not-at-top

      _assert_eager_module(eager_b)
    else:
      raise AssertionError('Expected RuntimeError in worker_b')

  _run_threads(worker_a, worker_b)
  assert builtins.__import__ is orig_import


def test_external_import_wrapper_composition():
  orig_import = builtins.__import__

  with mock.patch('builtins.__import__', wraps=orig_import) as outer_wrapper:
    lazy_entered = threading.Event()
    sibling_done = threading.Event()

    def lazy_worker() -> None:
      with epy.lazy_imports():
        lazy_entered.set()
        assert sibling_done.wait(timeout=_THREAD_TIMEOUT_S)
        import math as lazy_math  # pylint: disable=g-import-not-at-top

        _assert_lazy(lazy_math)

    def sibling_worker() -> None:
      assert lazy_entered.wait(timeout=_THREAD_TIMEOUT_S)
      try:
        import json as sibling_json  # pylint: disable=g-import-not-at-top

        _assert_eager_module(sibling_json)
      finally:
        sibling_done.set()

    _run_threads(lazy_worker, sibling_worker)
    assert any(
        call.args and call.args[0] == 'json'
        for call in outer_wrapper.call_args_list
    )
    assert builtins.__import__ is outer_wrapper

  assert builtins.__import__ is orig_import


def test_external_import_wrapper_staggered_exit_no_crash():
  orig_import = builtins.__import__
  lazy_entered = threading.Event()
  patch_entered = threading.Event()
  lazy_exited = threading.Event()

  def lazy_worker() -> None:
    try:
      with epy.lazy_imports():
        lazy_entered.set()
        assert patch_entered.wait(timeout=_THREAD_TIMEOUT_S)
    finally:
      lazy_exited.set()

  def patch_worker() -> None:
    assert lazy_entered.wait(timeout=_THREAD_TIMEOUT_S)
    with mock.patch('builtins.__import__', wraps=orig_import) as inner_patch:
      patch_entered.set()
      assert lazy_exited.wait(timeout=_THREAD_TIMEOUT_S)
      assert builtins.__import__ is inner_patch

  try:
    _run_threads(lazy_worker, patch_worker)

    # Exiting mock.patch after lazy_imports() strands the dispatcher; importing
    # must fall back cleanly instead of failing with NoneType not callable.
    import json as post_exit_json  # pylint: disable=g-import-not-at-top

    _assert_eager_module(post_exit_json)

    kw_math = builtins.__import__('math', globals=globals(), locals=locals())
    _assert_eager_module(kw_math)

    with epy.lazy_imports():
      assert builtins.__import__ is not orig_import
    assert builtins.__import__ is orig_import
  finally:
    builtins.__import__ = orig_import


def test_no_deadlock_when_original_import_spawns_thread():
  def spawn_child() -> None:
    def child_worker() -> None:
      with epy.lazy_imports():
        import json as child_json  # pylint: disable=g-import-not-at-top

        _assert_lazy(child_json)

    _run_threads(child_worker)

  _run_with_triggered_original_import(spawn_child)


def test_no_deadlock_when_original_import_reenters_lazy_imports():
  def reenter() -> None:
    with epy.lazy_imports():
      import json as reentrant_json  # pylint: disable=g-import-not-at-top

      _assert_lazy(reentrant_json)

  _run_with_triggered_original_import(reenter)


def test_zero_overhead_restoration():
  orig_import = builtins.__import__
  with epy.lazy_imports():
    assert builtins.__import__ is not orig_import
    with epy.lazy_imports():
      assert builtins.__import__ is not orig_import
    assert builtins.__import__ is not orig_import
  assert builtins.__import__ is orig_import


def test_parallel_stress_lazy_and_sibling_threads():
  orig_import = builtins.__import__
  num_lazy_threads = 10
  num_sibling_threads = 6
  iterations = 30
  start_barrier = threading.Barrier(
      num_lazy_threads + num_sibling_threads, timeout=_THREAD_TIMEOUT_S
  )

  def lazy_worker() -> None:
    start_barrier.wait()
    for i in range(iterations):
      mode = i % 3
      if mode == 0:
        with epy.lazy_imports():
          import json as lazy_json  # pylint: disable=g-import-not-at-top

          _assert_lazy(lazy_json)
      elif mode == 1:
        with epy.lazy_imports():
          with epy.lazy_imports():
            import math as lazy_math  # pylint: disable=g-import-not-at-top

            _assert_lazy(lazy_math)
      else:
        try:
          with epy.lazy_imports():
            import collections as lazy_collections  # pylint: disable=g-import-not-at-top

            _assert_lazy(lazy_collections)
            raise RuntimeError('expected stress error')
        except RuntimeError:
          pass
        else:
          raise AssertionError('Expected RuntimeError in stress worker')
      import itertools as eager_after  # pylint: disable=g-import-not-at-top

      _assert_eager_module(eager_after)

  def sibling_worker() -> None:
    start_barrier.wait()
    for _ in range(iterations):
      import json  # pylint: disable=g-import-not-at-top
      from math import sqrt  # pylint: disable=g-import-not-at-top,g-importing-member

      _assert_eager_module(json)
      _assert_eager_callable(sqrt)
      assert sqrt(16) == 4.0

  workers = [lazy_worker] * num_lazy_threads + [
      sibling_worker
  ] * num_sibling_threads
  _run_threads(*workers)

  assert builtins.__import__ is orig_import
  from operator import add  # pylint: disable=g-import-not-at-top,g-importing-member

  _assert_eager_callable(add)
  assert add(2, 3) == 5
