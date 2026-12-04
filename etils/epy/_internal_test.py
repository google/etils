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

import builtins
import collections
import contextlib
import functools
import gc
import importlib
import importlib.util
import inspect
import math
import os
import pathlib
import signal
import sys
import threading
import time
import typing
from typing import Any
from unittest import mock
import warnings
import weakref

from etils.epy import _import_test_utils
from etils.epy import _internal
import pytest


@pytest.fixture(autouse=True)
def _restore_builtin_import():
  """Restores `builtins.__import__` after each test to isolate failures."""
  original_import = builtins.__import__
  try:
    yield
  finally:
    builtins.__import__ = original_import


def _make_sentinel_import(tag: str) -> _internal.ImportFn:
  """Returns a fake import function tagging every imported module name."""

  def _fake_import(
      name: str,
      globals_=None,
      locals_=None,
      fromlist: tuple[str, ...] = (),
      level: int = 0,
  ) -> Any:
    del globals_, locals_, fromlist, level
    return f'{tag}:{name}'

  return _fake_import


def test_override_import_thread_isolation_uncached_and_relative(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
):
  original_import = builtins.__import__
  entered = threading.Event()
  done = threading.Event()
  worker_results: list[Any] = []
  worker_errors: list[BaseException] = []

  with _import_test_utils.temp_package(
      tmp_path, monkeypatch, '_etils_internal_iso_pkg'
  ) as pkg_name:

    def _worker():
      try:
        assert entered.wait(timeout=5)
        # Uncached module load whose body executes a relative import (level=1).
        sub_mod = importlib.import_module(f'{pkg_name}.sub')
        worker_results.append(sub_mod.VALUE)
        worker_results.append(
            builtins.__import__(
                'collections',
                globals={},
                locals={},
                fromlist=('OrderedDict',),
                level=0,
            ).OrderedDict
        )
        worker_results.append(builtins.__import__('collections', fromlist=None))
      # Forward worker-thread failure to main test thread.
      except BaseException as exc:  # pylint: disable=broad-exception-caught
        worker_errors.append(exc)
      finally:
        done.set()

    thread = threading.Thread(target=_worker)
    thread.start()
    try:
      with _internal.override_import(_make_sentinel_import('main')):
        intercepted = builtins.__import__('fake_pkg')
        entered.set()
        assert done.wait(timeout=5)
        assert intercepted == 'main:fake_pkg'
    finally:
      entered.set()
      thread.join(timeout=5)

  assert not worker_errors
  assert worker_results == [42, collections.OrderedDict, collections]
  assert pkg_name not in sys.modules
  assert f'{pkg_name}.sub' not in sys.modules
  assert builtins.__import__ is original_import


def test_override_import_none_bypasses_outer_override_and_nests(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
):
  original_import = builtins.__import__

  # Standalone `override_import(None)` delegates cleanly and restores.
  with _internal.override_import(None):
    from collections import OrderedDict  # pylint: disable=g-import-not-at-top,g-importing-member

    assert OrderedDict is collections.OrderedDict
  assert builtins.__import__ is original_import

  sibling_seen: list[Any] = []
  bypass_ready = threading.Event()
  sibling_done = threading.Event()
  sibling_errors: list[BaseException] = []

  def _sibling():
    try:
      with _internal.override_import(_make_sentinel_import('sibling')):
        assert bypass_ready.wait(timeout=5)
        sibling_seen.append(builtins.__import__('other_pkg'))
    # Forward worker-thread failure to main test thread.
    except BaseException as exc:  # pylint: disable=broad-exception-caught
      sibling_errors.append(exc)
    finally:
      sibling_done.set()

  with _import_test_utils.temp_package(
      tmp_path, monkeypatch, '_etils_internal_bypass_pkg'
  ) as pkg_name:
    thread = threading.Thread(target=_sibling)
    thread.start()
    try:
      with _internal.override_import(_make_sentinel_import('outer')):
        assert builtins.__import__('before') == 'outer:before'
        with _internal.override_import(None):
          bypass_ready.set()
          assert sibling_done.wait(timeout=5)
          # Real uncached import with relative import bypasses outer override.
          sub_mod = importlib.import_module(f'{pkg_name}.sub')
          assert sub_mod.VALUE == 42
          # Re-entering an override inside `None` works and unwinds back to
          # `None`.
          with _internal.override_import(_make_sentinel_import('inner')):
            assert builtins.__import__('inside') == 'inner:inside'
          from collections import deque  # pylint: disable=g-import-not-at-top,g-importing-member

          assert deque is collections.deque
        assert builtins.__import__('after') == 'outer:after'
    finally:
      bypass_ready.set()
      thread.join(timeout=5)

  assert not sibling_errors
  assert sibling_seen == ['sibling:other_pkg']
  assert pkg_name not in sys.modules
  assert builtins.__import__ is original_import


def test_override_import_overlapping_exits_and_nested_restore():
  original_import = builtins.__import__
  a_entered = threading.Event()
  b_entered = threading.Event()
  a_exited = threading.Event()
  b_seen: list[Any] = []
  b_errors: list[BaseException] = []

  def _thread_b():
    try:
      assert a_entered.wait(timeout=5)
      with _internal.override_import(_make_sentinel_import('b')):
        b_entered.set()
        assert a_exited.wait(timeout=5)
        b_seen.append(builtins.__import__('mod_b'))
    # Forward worker-thread failure to main test thread.
    except BaseException as exc:  # pylint: disable=broad-exception-caught
      b_errors.append(exc)

  thread = threading.Thread(target=_thread_b)
  thread.start()
  try:
    with _internal.override_import(_make_sentinel_import('a_outer')):
      with _internal.override_import(_make_sentinel_import('a_inner')):
        assert builtins.__import__('m1') == 'a_inner:m1'
      assert builtins.__import__('m2') == 'a_outer:m2'
      a_entered.set()
      assert b_entered.wait(timeout=5)
    from collections import OrderedDict  # pylint: disable=g-import-not-at-top,g-importing-member

    assert OrderedDict is collections.OrderedDict
    a_exited.set()
  finally:
    a_entered.set()
    a_exited.set()
    thread.join(timeout=5)

  assert not b_errors
  assert b_seen == ['b:mod_b']
  assert builtins.__import__ is original_import


def test_override_import_exception_unwinds_thread_stack():
  original_import = builtins.__import__
  with _import_test_utils.hold_context_in_sibling_thread(
      lambda: _internal.override_import(_make_sentinel_import('sibling'))
  ):
    with pytest.raises(RuntimeError, match='boom'):
      with _internal.override_import(_make_sentinel_import('raising')):
        raise RuntimeError('boom')

    # Sibling still holds the dispatcher active, so a normal import on the main
    # thread only succeeds if the exception unwound this thread's stack.
    from collections import OrderedDict  # pylint: disable=g-import-not-at-top,g-importing-member

    assert OrderedDict is collections.OrderedDict

  assert builtins.__import__ is original_import


def test_override_import_external_hook_preserved_and_magic_mock_delegated():
  original_import = builtins.__import__

  def _external_import(*args, **kwargs):
    return original_import(*args, **kwargs)

  try:
    with _internal.override_import(_make_sentinel_import('outer')):
      builtins.__import__ = _external_import
    assert builtins.__import__ is _external_import
  finally:
    builtins.__import__ = original_import

  # An outer MagicMock on builtins.__import__ is delegated to by sibling
  # threads and restored on exit without attribute probing corruption.
  entered = threading.Event()
  done = threading.Event()
  worker_errors: list[BaseException] = []

  def _worker():
    try:
      assert entered.wait(timeout=5)
      from collections import OrderedDict  # pylint: disable=g-import-not-at-top,g-importing-member

      assert OrderedDict is collections.OrderedDict
    # Forward worker-thread failure to main test thread.
    except BaseException as exc:  # pylint: disable=broad-exception-caught
      worker_errors.append(exc)
    finally:
      done.set()

  with mock.patch.object(
      builtins, '__import__', wraps=original_import
  ) as outer_mock:
    thread = threading.Thread(target=_worker)
    thread.start()
    try:
      with _internal.override_import(_make_sentinel_import('inner')):
        entered.set()
        assert done.wait(timeout=5)
    finally:
      entered.set()
      thread.join(timeout=5)
    assert builtins.__import__ is outer_mock
    assert outer_mock.called

  assert not worker_errors
  assert builtins.__import__ is original_import

  # Custom-metaclass import hooks must not have metaclass `__getattr__` probed.
  class _ProbingMeta(type):

    def __getattr__(cls, name: str) -> Any:
      raise AssertionError(f'Unexpected metaclass attribute probe: {name}')

  class _MetaHook(metaclass=_ProbingMeta):

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
      return original_import(*args, **kwargs)

  meta_hook = _MetaHook()
  try:
    builtins.__import__ = meta_hook
    with _internal.override_import(_make_sentinel_import('over_meta')):
      assert builtins.__import__('pkg') == 'over_meta:pkg'
    assert builtins.__import__ is meta_hook
  finally:
    builtins.__import__ = original_import

  # Exiting cleanly drops all internal references to the retired dispatcher.
  with _internal.override_import(_make_sentinel_import('gc_check')):
    dispatcher_ref = weakref.ref(builtins.__import__)
  gc.collect()
  assert dispatcher_ref() is None
  assert builtins.__import__ is original_import


def test_override_import_sibling_enters_during_external_override_inside_outer():
  original_import = builtins.__import__
  override_active = threading.Event()
  sibling_entered = threading.Event()
  non_active_done = threading.Event()
  release_sibling = threading.Event()
  outer_restored = threading.Event()
  reuser_entered = threading.Event()
  release_reuser = threading.Event()
  external_calls: list[str] = []
  sibling_seen: list[Any] = []
  reuser_dispatchers: list[Any] = []
  errors: list[BaseException] = []

  def _custom_import(name, *args, **kwargs):
    external_calls.append(name)
    return original_import(name, *args, **kwargs)

  def _sibling():
    try:
      assert override_active.wait(timeout=5)
      with _internal.override_import(_make_sentinel_import('sibling_inner')):
        sibling_entered.set()
        sibling_seen.append(builtins.__import__('sib_mod'))
        assert non_active_done.wait(timeout=5)
        assert release_sibling.wait(timeout=5)
    # Forward worker-thread failure to main test thread.
    except BaseException as exc:  # pylint: disable=broad-exception-caught
      errors.append(exc)

  def _non_active_worker():
    try:
      assert sibling_entered.wait(timeout=5)
      from collections import OrderedDict  # pylint: disable=g-import-not-at-top,g-importing-member

      assert OrderedDict is collections.OrderedDict
    # Forward worker-thread failure to main test thread.
    except BaseException as exc:  # pylint: disable=broad-exception-caught
      errors.append(exc)
    finally:
      non_active_done.set()

  def _outer_reuser():
    try:
      assert outer_restored.wait(timeout=5)
      with _internal.override_import(_make_sentinel_import('reuser')):
        reuser_dispatchers.append(builtins.__import__)
        reuser_entered.set()
        assert release_reuser.wait(timeout=5)
    # Forward worker-thread failure to main test thread.
    except BaseException as exc:  # pylint: disable=broad-exception-caught
      errors.append(exc)

  t_sibling = threading.Thread(target=_sibling)
  t_non_active = threading.Thread(target=_non_active_worker)
  t_reuser = threading.Thread(target=_outer_reuser)
  t_sibling.start()
  t_non_active.start()
  t_reuser.start()
  try:
    with _internal.override_import(_make_sentinel_import('outer')):
      outer_dispatcher = builtins.__import__
      with mock.patch.object(
          builtins, '__import__', side_effect=_custom_import
      ) as patched:
        override_active.set()
        assert sibling_entered.wait(timeout=5)
        assert non_active_done.wait(timeout=5)
        # While `t_sibling` wraps `_custom_import` in a newer dispatcher layer,
        # main-thread imports must fall through to `_custom_import` rather than
        # firing the main thread's older `outer` layer entry.
        assert builtins.__import__('math') is math
        assert 'math' in external_calls
        release_sibling.set()
        t_sibling.join(timeout=5)
        assert builtins.__import__ is patched
      # After `mock.patch` restores `outer_dispatcher`, a sibling entering
      # `override_import` must reuse `outer_dispatcher` rather than stacking.
      assert builtins.__import__ is outer_dispatcher
      outer_restored.set()
      assert reuser_entered.wait(timeout=5)
      assert reuser_dispatchers == [outer_dispatcher]
      assert builtins.__import__('still_outer') == 'outer:still_outer'
  finally:
    override_active.set()
    release_sibling.set()
    outer_restored.set()
    release_reuser.set()
    t_sibling.join(timeout=5)
    t_non_active.join(timeout=5)
    t_reuser.join(timeout=5)

  assert not errors
  assert sibling_seen == ['sibling_inner:sib_mod']
  assert 'collections' in external_calls
  assert builtins.__import__ is original_import


def test_override_import_out_of_order_hook_unwraps_detached_dispatcher():
  original_import = builtins.__import__
  outer_entered = threading.Event()
  inner_entered = threading.Event()
  outer_exited = threading.Event()
  reuser_entered = threading.Event()
  release_inner = threading.Event()
  reuser_exited = threading.Event()
  outer_dispatchers: list[Any] = []
  inner_dispatchers: list[Any] = []
  reuser_dispatchers: list[Any] = []
  errors: list[BaseException] = []

  def _inner_override():
    # Real external hook save/restore semantics (like `mock.patch(..., wraps)`
    # or wrapper hooks): saves `outer_dispatcher`, delegates through it, and
    # restores it on exit.
    assert outer_entered.wait(timeout=5)
    saved_import = builtins.__import__

    def _custom_import(*args, **kwargs):
      return saved_import(*args, **kwargs)

    try:
      builtins.__import__ = _custom_import
      with _internal.override_import(_make_sentinel_import('inner')):
        inner_dispatchers.append(builtins.__import__)
        inner_entered.set()
        assert outer_exited.wait(timeout=5)
        assert reuser_entered.wait(timeout=5)
        assert release_inner.wait(timeout=5)
      assert reuser_exited.wait(timeout=5)
      assert builtins.__import__ is _custom_import
      # Invoking the retired `saved_import` while `_custom_import` is still
      # installed must delegate without clobbering `builtins.__import__`.
      from collections import OrderedDict  # pylint: disable=g-import-not-at-top,g-importing-member

      assert OrderedDict is collections.OrderedDict
      assert builtins.__import__ is _custom_import
    # Forward worker-thread failure to main test thread.
    except BaseException as exc:  # pylint: disable=broad-exception-caught
      errors.append(exc)
    finally:
      builtins.__import__ = saved_import

  def _reuser():
    try:
      assert outer_exited.wait(timeout=5)
      with _internal.override_import(_make_sentinel_import('reuser')):
        reuser_dispatchers.append(builtins.__import__)
        reuser_entered.set()
        assert release_inner.wait(timeout=5)
      reuser_exited.set()
    # Forward worker-thread failure to main test thread.
    except BaseException as exc:  # pylint: disable=broad-exception-caught
      errors.append(exc)

  t_inner = threading.Thread(target=_inner_override)
  t_reuser = threading.Thread(target=_reuser)
  t_inner.start()
  t_reuser.start()
  try:
    with _internal.override_import(_make_sentinel_import('outer')):
      outer_dispatchers.append(builtins.__import__)
      outer_entered.set()
      assert inner_entered.wait(timeout=5)
    # Outer layer retired while inner layer is still on top; reuser shares the
    # inner dispatcher cleanly.
    outer_exited.set()
    assert reuser_entered.wait(timeout=5)
    release_inner.set()
  finally:
    outer_entered.set()
    outer_exited.set()
    release_inner.set()
    t_reuser.join(timeout=5)
    reuser_exited.set()
    t_inner.join(timeout=5)

  assert not errors
  assert reuser_dispatchers == inner_dispatchers
  # The out-of-order external hook restored the detached outer dispatcher.
  assert builtins.__import__ is outer_dispatchers[0]
  # The next normal import must not be intercepted and must self-unwrap
  # `builtins.__import__` back to `original_import`.
  from collections import OrderedDict  # pylint: disable=g-import-not-at-top,g-importing-member

  assert OrderedDict is collections.OrderedDict
  assert builtins.__import__ is original_import


def test_override_import_subsequent_override_unwraps_detached_dispatcher():
  original_import = builtins.__import__
  outer_entered = threading.Event()
  hook_installed = threading.Event()
  outer_exited = threading.Event()
  errors: list[BaseException] = []

  def _external_hook():
    def _custom_import(*args, **kwargs):
      return original_import(*args, **kwargs)

    assert outer_entered.wait(timeout=5)
    saved_import = builtins.__import__
    try:
      builtins.__import__ = _custom_import
      hook_installed.set()
      assert outer_exited.wait(timeout=5)
    # Forward worker-thread failure to main test thread.
    except BaseException as exc:  # pylint: disable=broad-exception-caught
      errors.append(exc)
    finally:
      builtins.__import__ = saved_import

  thread = threading.Thread(target=_external_hook)
  thread.start()
  try:
    with _internal.override_import(_make_sentinel_import('outer')):
      outer_dispatcher = builtins.__import__
      outer_entered.set()
      assert hook_installed.wait(timeout=5)
    outer_exited.set()
  finally:
    outer_entered.set()
    outer_exited.set()
    thread.join(timeout=5)

  assert not errors
  assert builtins.__import__ is outer_dispatcher
  outer_ref = weakref.ref(outer_dispatcher)
  del outer_dispatcher
  # Entering a new `override_import()` before any normal import must unwrap the
  # detached dispatcher immediately (without pinning it across `yield`) so
  # exiting restores `original_import`, not a stale hook.
  with _internal.override_import(_make_sentinel_import('fresh')):
    gc.collect()
    assert outer_ref() is None
    assert builtins.__import__('pkg') == 'fresh:pkg'
  assert builtins.__import__ is original_import


def test_override_import_autospec_mock_inside_outer_installs_real_layer():
  original_import = builtins.__import__
  with _internal.override_import(_make_sentinel_import('outer')):
    with mock.patch.object(
        builtins, '__import__', autospec=True, side_effect=original_import
    ) as autospec_mock:
      with _internal.override_import(_make_sentinel_import('inner')):
        assert builtins.__import__('pkg') == 'inner:pkg'
      assert builtins.__import__ is autospec_mock
    assert builtins.__import__('after') == 'outer:after'
  assert builtins.__import__ is original_import


def test_override_import_cross_thread_and_interleaved_generator_close():
  original_import = builtins.__import__

  # Cross-thread generator close pops the entering thread's stack.
  def _gen_cross():
    with _internal.override_import(_make_sentinel_import('gen_cross')):
      yield

  g_cross = _gen_cross()
  next(g_cross)
  close_errors: list[BaseException] = []

  def _closer():
    try:
      g_cross.close()
    # Forward worker-thread failure to main test thread.
    except BaseException as exc:  # pylint: disable=broad-exception-caught
      close_errors.append(exc)

  with _import_test_utils.hold_context_in_sibling_thread(
      lambda: _internal.override_import(_make_sentinel_import('sibling'))
  ):
    t_closer = threading.Thread(target=_closer)
    t_closer.start()
    t_closer.join(timeout=5)
    from collections import OrderedDict  # pylint: disable=g-import-not-at-top,g-importing-member

    assert OrderedDict is collections.OrderedDict

  assert not close_errors
  assert builtins.__import__ is original_import

  # Interleaved same-thread generator close removes only the generator's entry,
  # even when an intervening override separates two equal-callable contexts.
  shared_fn = _make_sentinel_import('shared')
  mid_fn = _make_sentinel_import('mid')

  def _gen_interleaved(fn: _internal.ImportFn | None):
    with _internal.override_import(fn):
      yield

  # Closing the outer equal-callable generator while an intervening override
  # and inner equal-callable context are open keeps the inner entry active.
  g1 = _gen_interleaved(shared_fn)
  next(g1)
  with _internal.override_import(mid_fn):
    with _internal.override_import(shared_fn):
      g1.close()
      assert builtins.__import__('still_active') == 'shared:still_active'
    assert builtins.__import__('after_inner') == 'mid:after_inner'
  assert builtins.__import__ is original_import

  # Exiting the inner equal-callable context while the outer generator stays
  # open removes only the inner entry and exposes the intervening override.
  g_outer = _gen_interleaved(shared_fn)
  next(g_outer)
  try:
    with _internal.override_import(mid_fn):
      with _internal.override_import(shared_fn):
        assert builtins.__import__('inner') == 'shared:inner'
      assert builtins.__import__('exposed_mid') == 'mid:exposed_mid'
    assert builtins.__import__('still_outer') == 'shared:still_outer'
  finally:
    g_outer.close()
  assert builtins.__import__ is original_import

  # Interleaved close of an `override_import(None)` generator preserves an
  # inner `override_import(None)` separated by a distinct override.
  with _internal.override_import(_make_sentinel_import('outer')):
    g_none = _gen_interleaved(None)
    next(g_none)
    with _internal.override_import(mid_fn):
      with _internal.override_import(None):
        g_none.close()
        assert builtins.__import__('math') is math
      assert builtins.__import__('after_none') == 'mid:after_none'
    assert builtins.__import__('after_mid') == 'outer:after_mid'
  assert builtins.__import__ is original_import

  g2 = _gen_interleaved(_make_sentinel_import('gen_only'))
  next(g2)
  with _internal.override_import(_make_sentinel_import('active')):
    g2.close()
    assert builtins.__import__('pkg') == 'active:pkg'
  assert builtins.__import__ is original_import


def test_override_import_forwards_all_args_and_preserves_metadata():
  original_import = builtins.__import__
  calls: list[tuple[Any, ...]] = []

  def _recording_import(
      name: str,
      globals_=None,
      locals_=None,
      fromlist: tuple[str, ...] = (),
      level: int = 0,
      /,
  ) -> Any:
    assert isinstance(fromlist, tuple)
    calls.append((name, globals_, locals_, fromlist, level))
    return f'recorded:{name}:{level}'

  g_dict = {'g': 1}
  l_dict = {'l': 2}
  with _internal.override_import(_recording_import):
    # Metadata and typing introspection hold for callers using functools.wraps.
    assert builtins.__import__.__name__ == '__import__'
    assert builtins.__import__.__qualname__ == '__import__'

    @functools.wraps(builtins.__import__)
    def _wrapped(*args, **kwargs):
      return builtins.__import__(*args, **kwargs)

    assert not typing.get_type_hints(_wrapped)
    assert set(_wrapped.__dict__) == {'__wrapped__'}
    assert (
        builtins.__import__('pos_pkg', g_dict, l_dict, ('sym',), 2)
        == 'recorded:pos_pkg:2'
    )
    assert (
        builtins.__import__(
            'kw_pkg',
            globals=g_dict,
            locals=l_dict,
            fromlist=['a', 'b'],
            level=3,
        )
        == 'recorded:kw_pkg:3'
    )
    assert (
        builtins.__import__('none_pkg', fromlist=None) == 'recorded:none_pkg:0'
    )
    assert (
        builtins.__import__('false_pkg', fromlist=typing.cast(Any, False))
        == 'recorded:false_pkg:0'
    )
    assert (
        builtins.__import__('zero_pkg', fromlist=typing.cast(Any, 0))
        == 'recorded:zero_pkg:0'
    )

  assert calls == [
      ('pos_pkg', g_dict, l_dict, ('sym',), 2),
      ('kw_pkg', g_dict, l_dict, ('a', 'b'), 3),
      ('none_pkg', None, None, (), 0),
      ('false_pkg', None, None, (), 0),
      ('zero_pkg', None, None, (), 0),
  ]
  assert builtins.__import__ is original_import


@contextlib.contextmanager
def _alarm_timeout(seconds: int = 3):
  """Raises `TimeoutError` if a lock self-deadlocks on POSIX platforms."""
  if not hasattr(signal, 'SIGALRM') or not hasattr(signal, 'alarm'):
    yield
    return

  def _on_alarm(signum, frame):
    del signum, frame
    raise TimeoutError(f'Timed out after {seconds}s (possible lock deadlock).')

  prev_handler = signal.signal(signal.SIGALRM, _on_alarm)
  signal.alarm(seconds)
  try:
    yield
  finally:
    signal.alarm(0)
    signal.signal(signal.SIGALRM, prev_handler)


def _trace_on_is_dispatcher_return(callback):
  """Returns a one-shot `sys.settrace` hook firing inside `state.lock`."""
  target_code = inspect.unwrap(_internal.override_import).__code__
  fired = False

  def _trace(frame, event, arg):
    nonlocal fired
    del arg
    if (
        not fired
        and event == 'return'
        and frame.f_code.co_name == '_is_dispatcher'
        and frame.f_back is not None
        and frame.f_back.f_code is target_code
    ):
      fired = True
      sys.settrace(None)
      callback()
    return _trace

  return _trace


def test_override_import_gc_and_signal_reentrancy():
  original_import = builtins.__import__

  # 1. Cyclic GC finalizing an abandoned suspended generator and an object
  # whose `__del__` re-enters `override_import()` while `state.lock` is held
  # must not deadlock or corrupt state.
  del_ran: list[Any] = []
  gen_closed: list[bool] = []

  def _cyclic_gen():
    with _internal.override_import(_make_sentinel_import('cyclic_gen')):
      try:
        holder: list[Any] = []
        holder.append(holder)
        yield holder
      finally:
        gen_closed.append(True)

  class _CyclicFinalizer:

    def __init__(self):
      self.cycle: Any = self

    def __del__(self):
      with _internal.override_import(_make_sentinel_import('from_del')):
        del_ran.append(builtins.__import__('del_mod'))

  gc_in_lock_ran: list[bool] = []
  gc_was_enabled = gc.isenabled()
  gc.disable()
  try:
    g = _cyclic_gen()
    holder = next(g)
    holder.append(g)
    del g, holder
    finalizer = _CyclicFinalizer()
    del finalizer

    def _trigger_gc_in_lock():
      gc.collect()
      gc_in_lock_ran.append(True)

    with _alarm_timeout():
      sys.settrace(_trace_on_is_dispatcher_return(_trigger_gc_in_lock))
      try:
        with _internal.override_import(_make_sentinel_import('main')):
          sys.settrace(None)
          assert builtins.__import__('pkg') == 'main:pkg'
      finally:
        sys.settrace(None)
  finally:
    if gc_was_enabled:
      gc.enable()
    gc.collect()

  assert gc_in_lock_ran == [True]
  assert gen_closed == [True]
  assert del_ran == ['from_del:del_mod']
  assert builtins.__import__ is original_import

  # 2. Signal handlers re-entering `override_import()`, mutating
  # `builtins.__import__`, or retiring the active dispatcher while `state.lock`
  # is held must not deadlock or be clobbered on fresh or reused entry paths.
  if hasattr(signal, 'SIGUSR1'):

    def _held_gen():
      with _internal.override_import(_make_sentinel_import('held')):
        yield

    # 2a. Fresh-dispatcher path: signal fires inside `state.lock`, re-enters
    # `override_import()`, and installs an external `builtins.__import__` hook.
    ext_calls: list[str] = []

    def _ext_hook(name: str, *args: Any, **kwargs: Any) -> Any:
      ext_calls.append(name)
      return original_import(name, *args, **kwargs)

    sig_ran: list[Any] = []

    def _fresh_handler(signum, frame):
      del signum, frame
      with _internal.override_import(_make_sentinel_import('sig')):
        sig_ran.append(builtins.__import__('sig_pkg'))
      builtins.__import__ = _ext_hook

    prev_handler = signal.signal(signal.SIGUSR1, _fresh_handler)
    try:
      with _alarm_timeout():
        sys.settrace(
            _trace_on_is_dispatcher_return(
                lambda: os.kill(os.getpid(), signal.SIGUSR1)
            )
        )
        try:
          with _internal.override_import(_make_sentinel_import('outer')):
            sys.settrace(None)
            assert builtins.__import__('outer_pkg') == 'outer:outer_pkg'
            with _internal.override_import(None):
              assert builtins.__import__('math') is math
        finally:
          sys.settrace(None)
      assert builtins.__import__ is _ext_hook
    finally:
      builtins.__import__ = original_import
      signal.signal(signal.SIGUSR1, prev_handler)

    assert sig_ran == ['sig:sig_pkg']
    assert 'math' in ext_calls

    # 2b. Reused-dispatcher path: signal fires inside `state.lock` after
    # `_is_dispatcher` saw an active layer, installs an external hook over the
    # active layer (keeping it active but shadowed), and re-enters
    # `override_import()`. Also checks a signal arriving on `entries.add` that
    # retires the active layer by closing its generator.
    held = _held_gen()
    next(held)
    reused_sig_ran: list[Any] = []
    shadow_calls: list[str] = []

    def _shadow_hook(name: str, *args: Any, **kwargs: Any) -> Any:
      shadow_calls.append(name)
      return original_import(name, *args, **kwargs)

    def _reused_shadow_handler(signum, frame):
      del signum, frame
      with _internal.override_import(_make_sentinel_import('reused_sig')):
        reused_sig_ran.append(builtins.__import__('rs_pkg'))
      builtins.__import__ = _shadow_hook

    prev_handler = signal.signal(signal.SIGUSR1, _reused_shadow_handler)
    try:
      with _alarm_timeout():
        sys.settrace(
            _trace_on_is_dispatcher_return(
                lambda: os.kill(os.getpid(), signal.SIGUSR1)
            )
        )
        try:
          with _internal.override_import(_make_sentinel_import('inner')):
            sys.settrace(None)
            assert builtins.__import__('after_sig') == 'inner:after_sig'
            with _internal.override_import(None):
              assert builtins.__import__('math') is math
        finally:
          sys.settrace(None)
      assert builtins.__import__ is _shadow_hook
    finally:
      builtins.__import__ = original_import
      signal.signal(signal.SIGUSR1, prev_handler)
      held.close()

    assert reused_sig_ran == ['reused_sig:rs_pkg']
    assert 'math' in shadow_calls
    assert builtins.__import__ is original_import

    # Retiring the reused dispatcher right at `entries.add` must also retry
    # onto a fresh dispatcher instead of attaching to the retired layer.
    held_retire = _held_gen()
    next(held_retire)
    target_code = inspect.unwrap(_internal.override_import).__code__
    saw_reused_check = False
    fired_retire = False

    def _retire_handler(signum, frame):
      del signum, frame
      held_retire.close()

    def _retire_profile(frame, event, arg):
      nonlocal saw_reused_check, fired_retire
      del arg
      if (
          event == 'return'
          and frame.f_code.co_name == '_is_dispatcher'
          and frame.f_back is not None
          and frame.f_back.f_code is target_code
      ):
        saw_reused_check = True
      elif (
          saw_reused_check
          and not fired_retire
          and event == 'c_call'
          and frame.f_code is target_code
      ):
        fired_retire = True
        sys.setprofile(None)
        os.kill(os.getpid(), signal.SIGUSR1)

    prev_handler = signal.signal(signal.SIGUSR1, _retire_handler)
    try:
      with _alarm_timeout():
        sys.setprofile(_retire_profile)
        try:
          with _internal.override_import(_make_sentinel_import('after_retire')):
            sys.setprofile(None)
            assert builtins.__import__('p') == 'after_retire:p'
        finally:
          sys.setprofile(None)
    finally:
      signal.signal(signal.SIGUSR1, prev_handler)
      held_retire.close()

    assert fired_retire
    assert builtins.__import__ is original_import

    # 2c. No C call runs between verifying `builtins.__import__` and publishing
    # `fresh_dispatcher`, so a signal arriving on the first post-check C call
    # wraps the published dispatcher rather than being overwritten by it.
    target_code = inspect.unwrap(_internal.override_import).__code__
    saw_is_dispatcher = False
    fired_c_call = False
    c_hook_calls: list[str] = []

    def _c_call_handler(signum, frame):
      del signum, frame
      prev = builtins.__import__

      def _wrapped_ext(name: str, *args: Any, **kwargs: Any) -> Any:
        c_hook_calls.append(name)
        return prev(name, *args, **kwargs)

      builtins.__import__ = _wrapped_ext

    def _profile(frame, event, arg):
      nonlocal saw_is_dispatcher, fired_c_call
      del arg
      if (
          event == 'return'
          and frame.f_code.co_name == '_is_dispatcher'
          and frame.f_back is not None
          and frame.f_back.f_code is target_code
      ):
        saw_is_dispatcher = True
      elif (
          saw_is_dispatcher
          and not fired_c_call
          and event == 'c_call'
          and frame.f_code is target_code
      ):
        fired_c_call = True
        sys.setprofile(None)
        os.kill(os.getpid(), signal.SIGUSR1)

    prev_handler = signal.signal(signal.SIGUSR1, _c_call_handler)
    try:
      with _alarm_timeout():
        sys.setprofile(_profile)
        try:
          with _internal.override_import(_make_sentinel_import('pub')):
            sys.setprofile(None)
            assert builtins.__import__('pub_pkg') == 'pub:pub_pkg'
        finally:
          sys.setprofile(None)
      assert builtins.__import__ is not original_import
      assert builtins.__import__('math') is math
    finally:
      builtins.__import__ = original_import
      signal.signal(signal.SIGUSR1, prev_handler)

    assert fired_c_call
    assert 'pub_pkg' in c_hook_calls
    assert 'math' in c_hook_calls


def test_override_import_keyboard_interrupt_leaves_no_leaked_state():
  original_import = builtins.__import__
  target_code = inspect.unwrap(_internal.override_import).__code__

  def _run_with_interrupt_at(target_step: int) -> bool:
    step = 0
    hit = False
    seen_lines: set[int] = set()

    def _trace(frame, event, arg):
      nonlocal step, hit
      del arg
      if frame.f_code is target_code and event == 'line':
        # Skip CPython's synthetic revisit to the `with state.lock:` header
        # right before `RLock.__exit__`, which would abort the lock release.
        if frame.f_lineno in seen_lines:
          return _trace
        seen_lines.add(frame.f_lineno)
        step += 1
        if step == target_step:
          hit = True
          raise KeyboardInterrupt('injected')
      return _trace

    sys.settrace(_trace)
    try:
      with _internal.override_import(_make_sentinel_import('interrupted')):
        # Entry completed cleanly; disable trace before teardown so we test
        # every entry line up to `yield` without aborting `finally:`.
        sys.settrace(None)
        if target_step == 0:
          raise KeyboardInterrupt('body')
    except KeyboardInterrupt:
      pass
    finally:
      sys.settrace(None)
    return hit

  # Verify `KeyboardInterrupt` raised inside the `with` body unwinds cleanly.
  _run_with_interrupt_at(0)
  assert builtins.__import__ is original_import
  assert builtins.__import__('math') is math

  # Fresh-dispatcher path: every entry line boundary must unwind cleanly.
  hit_count = 0
  for step_idx in range(1, 40):
    if _run_with_interrupt_at(step_idx):
      hit_count += 1
      assert builtins.__import__ is original_import
      assert builtins.__import__('math') is math
  assert hit_count >= 5

  # Reused-dispatcher path: sibling holds the dispatcher open while main
  # thread is interrupted at every entry line boundary.
  with _import_test_utils.hold_context_in_sibling_thread(
      lambda: _internal.override_import(_make_sentinel_import('sibling'))
  ):
    reused_hits = 0
    for step_idx in range(1, 40):
      if _run_with_interrupt_at(step_idx):
        reused_hits += 1
        assert builtins.__import__('math') is math
    assert reused_hits >= 5

  assert builtins.__import__ is original_import

  # Real async `ITIMER_REAL` interrupts while unwrapping a multi-hop retired
  # dispatcher chain must not leak `state.lock` (a second thread must still
  # acquire `override_import()` cleanly afterward), and unwrapping must clear
  # the full retired chain back to `original_import`.
  retired_chain: list[Any] = []
  for idx in range(200):
    try:
      with _internal.override_import(_make_sentinel_import(f'retired_{idx}')):
        detached = builtins.__import__
        builtins.__import__ = original_import
      retired_chain.append(detached)
    finally:
      builtins.__import__ = original_import
  for prev_disp, cur_disp in zip(retired_chain, retired_chain[1:]):
    cur_disp.original_import = prev_disp

  # First verify multi-hop unwrapping clears the full retired chain.
  builtins.__import__ = retired_chain[-1]
  with _internal.override_import(_make_sentinel_import('unwrapped_all')):
    assert builtins.__import__('pkg') == 'unwrapped_all:pkg'
  assert builtins.__import__ is original_import

  if hasattr(signal, 'setitimer') and hasattr(signal, 'ITIMER_REAL'):
    armed = False

    def _raise_kb_interrupt(signum, frame):
      nonlocal armed
      del signum, frame
      if armed:
        armed = False
        raise KeyboardInterrupt('itimer')

    prev_alrm = signal.signal(signal.SIGALRM, _raise_kb_interrupt)
    interrupted_runs = 0
    try:
      signal.setitimer(signal.ITIMER_REAL, 0.0002, 0.0002)
      deadline = time.monotonic() + 0.5
      while interrupted_runs < 15 and time.monotonic() < deadline:
        builtins.__import__ = retired_chain[-1]
        try:
          armed = True
          with _internal.override_import(_make_sentinel_import('itimer')):
            # Disarm once entry succeeds so `ITIMER_REAL` targets entry and
            # unwrapping rather than aborting `finally:` teardown.
            armed = False
        except KeyboardInterrupt:
          interrupted_runs += 1
        finally:
          armed = False
    finally:
      armed = False
      signal.setitimer(signal.ITIMER_REAL, 0)
      signal.signal(signal.SIGALRM, prev_alrm)
      builtins.__import__ = original_import

    assert interrupted_runs > 0
    # Verify `state.lock` was not leaked by running `override_import()` on a
    # second thread (a leaked `RLock` still owned by the main thread would
    # permanently deadlock another thread).
    worker_errors: list[BaseException] = []

    def _check_lock_unleaked():
      try:
        with _internal.override_import(_make_sentinel_import('other_thread')):
          assert builtins.__import__('ok') == 'other_thread:ok'
      # Forward worker-thread failure to main test thread.
      except BaseException as exc:  # pylint: disable=broad-exception-caught
        worker_errors.append(exc)

    worker = threading.Thread(target=_check_lock_unleaked, daemon=True)
    worker.start()
    worker.join(timeout=2)
    assert not worker.is_alive()
    assert not worker_errors
    assert builtins.__import__ is original_import


def test_override_import_reload_and_separate_module_load():
  original_import = builtins.__import__

  # 1. `importlib.reload(_internal)` preserves active override stacks and lock.
  with _internal.override_import(_make_sentinel_import('outer')):
    outer_dispatcher = builtins.__import__
    with _internal.override_import(None):
      importlib.reload(_internal)
    assert builtins.__import__('still_outer') == 'outer:still_outer'
    with _internal.override_import(_make_sentinel_import('inner')):
      assert builtins.__import__ is outer_dispatcher
      assert builtins.__import__('inner_pkg') == 'inner:inner_pkg'
    assert builtins.__import__('back_to_outer') == 'outer:back_to_outer'
  assert builtins.__import__ is original_import

  # 2. Separate module instance (simulating `ecolab.clear_cached_modules` /
  # `ReloadMode.UPDATE_INPLACE`) shares process-wide state anchored on `sys`,
  # does not register duplicate atfork hooks, supports `override_import(None)`
  # bypass across module copies, and restores `original_import` cleanly.
  spec = importlib.util.spec_from_file_location(
      '_etils_internal_reloaded_copy', _internal.__file__
  )
  assert spec is not None and spec.loader is not None
  fresh_internal = importlib.util.module_from_spec(spec)
  if hasattr(os, 'register_at_fork'):
    with mock.patch.object(
        os, 'register_at_fork', wraps=os.register_at_fork
    ) as mock_atfork:
      spec.loader.exec_module(fresh_internal)
    mock_atfork.assert_not_called()
  else:
    spec.loader.exec_module(fresh_internal)

  # `override_import(None)` from the reloaded copy bypasses an outer override
  # opened via the original module copy.
  with _internal.override_import(_make_sentinel_import('outer_orig')):
    with fresh_internal.override_import(None):
      assert builtins.__import__('math') is math
    assert builtins.__import__('still_orig') == 'outer_orig:still_orig'
  assert builtins.__import__ is original_import

  a_entered = threading.Event()
  b_entered = threading.Event()
  a_exited = threading.Event()
  b_seen: list[Any] = []
  errors: list[BaseException] = []

  def _thread_b():
    try:
      assert a_entered.wait(timeout=5)
      with fresh_internal.override_import(_make_sentinel_import('new_mod')):
        b_entered.set()
        assert a_exited.wait(timeout=5)
        b_seen.append(builtins.__import__('from_b'))
    # Forward worker-thread failures to the main test thread.
    except BaseException as exc:  # pylint: disable=broad-exception-caught
      errors.append(exc)

  thread = threading.Thread(target=_thread_b)
  thread.start()
  try:
    with _internal.override_import(_make_sentinel_import('old_mod')):
      a_entered.set()
      assert b_entered.wait(timeout=5)
      assert builtins.__import__('from_a') == 'old_mod:from_a'
    a_exited.set()
  finally:
    a_entered.set()
    a_exited.set()
    thread.join(timeout=5)

  assert not errors
  assert b_seen == ['new_mod:from_b']
  # Because both module copies share one state and dispatcher layer, exiting
  # Thread B restores `original_import` directly (no stranded retired layer).
  assert builtins.__import__ is original_import


def _run_in_forked_child(child_fn) -> float:
  """Runs `child_fn` in a forked child and returns parent post-fork time."""
  read_fd, write_fd = os.pipe()
  with warnings.catch_warnings():
    warnings.simplefilter('ignore', DeprecationWarning)
    pid = os.fork()
  if pid == 0:
    os.close(read_fd)
    status = b'ok'
    try:
      if hasattr(signal, 'alarm'):
        signal.alarm(5)
      child_fn()
    # Forward child-process failure over pipe.
    except BaseException as exc:  # pylint: disable=broad-exception-caught
      status = f'err:{type(exc).__name__}:{exc}'.encode()
    finally:
      os.write(write_fd, status)
      os.close(write_fd)
      os._exit(0)
  parent_after_fork = time.monotonic()
  os.close(write_fd)
  try:
    data = b''
    while True:
      chunk = os.read(read_fd, 4096)
      if not chunk:
        break
      data += chunk
  finally:
    os.close(read_fd)
    _, wait_status = os.waitpid(pid, 0)
  assert os.WIFEXITED(wait_status) and os.WEXITSTATUS(wait_status) == 0
  assert data == b'ok', data.decode(errors='replace')
  return parent_after_fork


def test_override_import_fork_safety():
  if not hasattr(os, 'fork'):
    pytest.skip('os.fork is unavailable on this platform.')

  original_import = builtins.__import__

  # 1. Fork while a sibling holds an active override: child must unwrap the
  # dead sibling's dispatcher immediately and allow both its main thread and
  # newly spawned threads to enter `override_import()` without deadlocking.
  with _import_test_utils.hold_context_in_sibling_thread(
      lambda: _internal.override_import(_make_sentinel_import('sibling'))
  ):

    def _child_unwrapped():
      assert builtins.__import__ is original_import
      with _internal.override_import(_make_sentinel_import('child')):
        assert builtins.__import__('pkg') == 'child:pkg'
      assert builtins.__import__ is original_import

      # A worker thread spawned inside the forked child acquires `state.lock`
      # from a different thread ID, catching any failure to reset the lock.
      worker_errors: list[BaseException] = []

      def _child_worker():
        try:
          with _internal.override_import(_make_sentinel_import('child_t')):
            assert builtins.__import__('tp') == 'child_t:tp'
        # Forward child worker-thread failures to child main thread.
        except BaseException as exc:  # pylint: disable=broad-exception-caught
          worker_errors.append(exc)

      worker = threading.Thread(target=_child_worker, daemon=True)
      worker.start()
      worker.join(timeout=2)
      assert not worker.is_alive()
      assert not worker_errors
      assert builtins.__import__ is original_import

    _run_in_forked_child(_child_unwrapped)

  # 2. Fork while both calling thread and sibling hold overrides: child keeps
  # calling thread's override, prunes the dead sibling's entry, and restores
  # `original_import` cleanly when the child closes its own override.
  with _import_test_utils.hold_context_in_sibling_thread(
      lambda: _internal.override_import(_make_sentinel_import('sibling'))
  ):
    stack = contextlib.ExitStack()
    try:
      stack.enter_context(
          _internal.override_import(_make_sentinel_import('parent'))
      )
      assert builtins.__import__('p') == 'parent:p'

      def _child_own_override():
        assert builtins.__import__('c') == 'parent:c'
        with _internal.override_import(_make_sentinel_import('child_inner')):
          assert builtins.__import__('ci') == 'child_inner:ci'
        assert builtins.__import__('c2') == 'parent:c2'
        stack.close()
        assert builtins.__import__ is original_import

      _run_in_forked_child(_child_own_override)
    finally:
      stack.close()

  # 3. Deterministic lock contention across `os.fork()`: hold `state.lock` in a
  # sibling thread via trace hook while the main thread forks. Verifies
  # `_before_fork` waits for the sibling to release `state.lock`,
  # `_after_fork_in_parent` releases it so the sibling can exit cleanly, and
  # the child does not deadlock.
  lock_held = threading.Event()
  sibling_releasing_at: list[float] = []
  holder_errors: list[BaseException] = []

  def _lock_holder():
    def _pause_in_lock():
      lock_held.set()
      time.sleep(0.15)
      sibling_releasing_at.append(time.monotonic())

    sys.settrace(_trace_on_is_dispatcher_return(_pause_in_lock))
    try:
      with _internal.override_import(_make_sentinel_import('holder')):
        sys.settrace(None)
        assert builtins.__import__('held') == 'holder:held'
    # Forward worker-thread failures to the main test thread.
    except BaseException as exc:  # pylint: disable=broad-exception-caught
      holder_errors.append(exc)
    finally:
      sys.settrace(None)

  thread = threading.Thread(target=_lock_holder)
  thread.start()
  try:
    assert lock_held.wait(timeout=5)

    def _child_after_contention():
      assert builtins.__import__ is original_import
      with _internal.override_import(_make_sentinel_import('child')):
        assert builtins.__import__('ok') == 'child:ok'
      assert builtins.__import__ is original_import

    parent_after_fork = _run_in_forked_child(_child_after_contention)
  finally:
    thread.join(timeout=5)

  assert not thread.is_alive()
  assert not holder_errors
  assert len(sibling_releasing_at) == 1
  assert parent_after_fork >= sibling_releasing_at[0]

  # 4. Fork while a separate reloaded module copy owns the active dispatcher:
  # the initial module's registered atfork handler must still recognize and
  # unwrap the reloaded copy's `_ImportDispatcher` via `_DISPATCHER_MARKER`.
  spec = importlib.util.spec_from_file_location(
      '_etils_internal_fork_reloaded_copy', _internal.__file__
  )
  assert spec is not None and spec.loader is not None
  reloaded_internal = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(reloaded_internal)
  with _import_test_utils.hold_context_in_sibling_thread(
      lambda: reloaded_internal.override_import(
          _make_sentinel_import('reloaded_sibling')
      )
  ):

    def _child_unwraps_reloaded():
      assert builtins.__import__ is original_import

    _run_in_forked_child(_child_unwraps_reloaded)

  assert builtins.__import__ is original_import
