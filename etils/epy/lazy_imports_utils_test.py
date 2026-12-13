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
import collections
import importlib
import pathlib
import sys
import threading
from typing import Any
from unittest import mock

from etils import ecolab
from etils import epy
from etils.epy import _import_test_utils
import pytest


@pytest.fixture(autouse=True)
def _clear_cache():
  # Reset the cache for each test
  ecolab.clear_cached_modules('tensorflow_datasets')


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


def test_thread_isolation_uncached_relative_and_lazy_resolution(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
):
  original_import = builtins.__import__
  entered = threading.Event()
  done = threading.Event()
  worker_results: list[Any] = []
  worker_errors: list[BaseException] = []

  with (
      _import_test_utils.temp_package(
          tmp_path, monkeypatch, '_etils_lazy_iso_uncached_pkg'
      ) as uncached_pkg,
      _import_test_utils.temp_package(
          tmp_path, monkeypatch, '_etils_lazy_iso_resolve_pkg'
      ) as lazy_pkg,
  ):
    # Capture a LazyModule before entering the concurrent lazy_imports block.
    with epy.lazy_imports():
      lazy_root: Any = builtins.__import__(f'{lazy_pkg}.sub')
    lazy_sub = lazy_root.sub
    assert isinstance(lazy_sub, epy.lazy_imports_utils.LazyModule)
    assert lazy_pkg not in sys.modules

    def _worker():
      try:
        assert entered.wait(timeout=5)
        # Uncached package load executing a relative import (`level=1`).
        uncached_sub = importlib.import_module(f'{uncached_pkg}.sub')
        worker_results.append(uncached_sub.VALUE)
        # Resolving an uncached LazyModule on a sibling thread while another
        # thread holds `epy.lazy_imports()` must load the real module and value.
        worker_results.append(lazy_sub.VALUE)
        worker_results.append(builtins.__import__('collections', fromlist=None))
      # Forward worker-thread failure to main test thread.
      except BaseException as exc:  # pylint: disable=broad-exception-caught
        worker_errors.append(exc)
      finally:
        done.set()

    thread = threading.Thread(target=_worker)
    thread.start()
    try:
      with epy.lazy_imports():
        import tensorflow_datasets as tfds  # pylint: disable=g-import-not-at-top

        entered.set()
        assert done.wait(timeout=5)
        assert isinstance(tfds, epy.lazy_imports_utils.LazyModule)
    finally:
      entered.set()
      thread.join(timeout=5)

    assert f'{lazy_pkg}.sub' in sys.modules

  assert not worker_errors
  assert worker_results == [42, 42, collections]
  assert uncached_pkg not in sys.modules
  assert lazy_pkg not in sys.modules
  assert builtins.__import__ is original_import


def test_overlapping_contexts_across_threads():
  original_import = builtins.__import__
  a_entered = threading.Event()
  b_entered = threading.Event()
  a_exited = threading.Event()
  b_errors: list[BaseException] = []
  b_lazy_mod: list[Any] = []

  def _thread_b():
    try:
      assert a_entered.wait(timeout=5)
      with epy.lazy_imports(error_callback='thread_b_hint'):
        b_entered.set()
        assert a_exited.wait(timeout=5)
        # Intentional missing module to exercise lazy import.
        import nonexistent_for_thread_b  # pylint: disable=g-import-not-at-top,unused-import  # pyrefly: ignore[missing-import]

        b_lazy_mod.append(nonexistent_for_thread_b)
    # Forward worker-thread failure to main test thread.
    except BaseException as exc:  # pylint: disable=broad-exception-caught
      b_errors.append(exc)

  thread = threading.Thread(target=_thread_b)
  thread.start()
  try:
    with epy.lazy_imports(error_callback='thread_a_hint'):
      a_entered.set()
      assert b_entered.wait(timeout=5)
    # Thread A exited while Thread B is still active: Thread A gets normal
    # imports while Thread B keeps its lazy imports and error callback.
    from collections import OrderedDict  # pylint: disable=g-import-not-at-top,g-importing-member

    assert OrderedDict is collections.OrderedDict
    a_exited.set()
  finally:
    a_entered.set()
    a_exited.set()
    thread.join(timeout=5)

  assert not b_errors
  assert len(b_lazy_mod) == 1
  assert isinstance(b_lazy_mod[0], epy.lazy_imports_utils.LazyModule)
  with pytest.raises(ImportError, match='thread_b_hint'):
    _ = b_lazy_mod[0].attr
  assert builtins.__import__ is original_import


def test_nested_contexts_restore_outer_callbacks():
  original_import = builtins.__import__
  with epy.lazy_imports(error_callback='outer_hint'):
    with epy.lazy_imports(error_callback='inner_hint'):
      # Intentional missing module to exercise lazy import.
      import nonexistent_inner  # pylint: disable=g-import-not-at-top,unused-import  # pyrefly: ignore[missing-import]
    # Intentional missing module to exercise lazy import.
    import nonexistent_outer  # pylint: disable=g-import-not-at-top,unused-import  # pyrefly: ignore[missing-import]

  assert builtins.__import__ is original_import
  with pytest.raises(ModuleNotFoundError, match='inner_hint') as exc_info:
    _ = nonexistent_inner.attr
  assert exc_info.value.name == 'nonexistent_inner'
  with pytest.raises(ImportError, match='outer_hint'):
    _ = nonexistent_outer.attr


def test_exception_restores_import_and_thread_state():
  original_import = builtins.__import__
  with _import_test_utils.hold_context_in_sibling_thread(epy.lazy_imports):
    with pytest.raises(RuntimeError, match='boom'):
      with epy.lazy_imports():
        raise RuntimeError('boom')

    # Sibling still holds the dispatcher active, so a normal import on the main
    # thread only succeeds if the exception unwound this thread's stack.
    from collections import OrderedDict  # pylint: disable=g-import-not-at-top,g-importing-member

    assert OrderedDict is collections.OrderedDict

  assert builtins.__import__ is original_import


def test_nested_lazy_imports_under_external_import_override():
  original_import = builtins.__import__
  with epy.lazy_imports(error_callback='outer_hint'):
    with mock.patch.object(
        builtins, '__import__', side_effect=original_import
    ) as outer_override:
      with epy.lazy_imports(error_callback='under_override_hint'):
        # Intentional missing module to exercise lazy import.
        import nonexistent_under_override  # pylint: disable=g-import-not-at-top,unused-import  # pyrefly: ignore[missing-import]

      assert builtins.__import__ is outer_override
      assert isinstance(
          nonexistent_under_override, epy.lazy_imports_utils.LazyModule
      )
    # Intentional missing module to exercise lazy import.
    import nonexistent_after_override  # pylint: disable=g-import-not-at-top,unused-import  # pyrefly: ignore[missing-import]

  assert builtins.__import__ is original_import
  with pytest.raises(ImportError, match='under_override_hint'):
    _ = nonexistent_under_override.attr
  with pytest.raises(ImportError, match='outer_hint'):
    _ = nonexistent_after_override.attr


def test_relative_import_raises_value_error():
  original_import = builtins.__import__
  with epy.lazy_imports():
    with pytest.raises(
        ValueError, match='Relative import statements not supported'
    ):
      builtins.__import__(
          'sub', globals={}, locals={}, fromlist=('x',), level=1
      )
  assert builtins.__import__ is original_import
