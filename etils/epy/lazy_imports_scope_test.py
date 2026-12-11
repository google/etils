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

"""Same-thread garbage collection inside lazy imports."""

import builtins
import gc
import json
import threading
import weakref

from etils import epy
import pytest


class _Node:

  def __init__(self):
    self.cycle = self


def _plain_import():
  from json import dumps  # pylint: disable=g-import-not-at-top,g-importing-member

  return dumps


def _relative_import():
  from . import env_utils  # pylint: disable=g-import-not-at-top

  return env_utils


@pytest.mark.parametrize('import_fn', [_plain_import, _relative_import])
def test_gc_finalizer_import_is_eager(import_fn):
  results = []

  def finalize():
    try:
      results.append(import_fn())
    except (ImportError, ValueError) as error:
      results.append(error)

  node = _Node()
  finalizer = weakref.finalize(node, finalize)
  with epy.lazy_imports():
    with epy.lazy_imports():
      del node
      gc.collect()
      assert isinstance(_plain_import(), epy.lazy_imports_utils.LazyModule)
    assert isinstance(_plain_import(), epy.lazy_imports_utils.LazyModule)

  assert not finalizer.alive
  assert results == [import_fn()]


def test_gc_finalizer_preserves_import_hook_and_exception_cleanup(monkeypatch):
  original = builtins.__import__
  callbacks = gc.callbacks.copy()
  imported = []
  results = []

  def tracking_import(name, *args, **kwargs):
    imported.append(name)
    return original(name, *args, **kwargs)

  monkeypatch.setattr(builtins, '__import__', tracking_import)
  node = _Node()
  weakref.finalize(node, lambda: results.append(_plain_import()))
  with pytest.raises(RuntimeError, match='scope failure'):
    with epy.lazy_imports():
      del node
      gc.collect()
      raise RuntimeError('scope failure')

  assert builtins.__import__ is tracking_import
  assert gc.callbacks == callbacks
  assert results == [json.dumps]
  assert 'json' in imported


def test_sibling_gc_does_not_suspend_lazy_imports():
  collecting = threading.Event()
  resume = threading.Event()
  resumed = []

  def finalize():
    collecting.set()
    resumed.append(resume.wait(timeout=5))

  def collect():
    node = _Node()
    weakref.finalize(node, finalize)
    del node
    gc.collect()

  with epy.lazy_imports():
    thread = threading.Thread(target=collect)
    thread.start()
    try:
      assert collecting.wait(timeout=5)
      assert isinstance(_plain_import(), epy.lazy_imports_utils.LazyModule)
    finally:
      resume.set()
      thread.join(timeout=5)
  assert not thread.is_alive()
  assert resumed == [True]


@pytest.mark.parametrize('phase', ['start', 'stop'])
def test_closing_earlier_scope_during_gc_preserves_later_scope(phase):
  def earlier_scope():
    with epy.lazy_imports():
      yield

  sibling = earlier_scope()
  results = []
  closed = []
  armed = False

  def close_sibling(current_phase, _):
    if armed and current_phase == phase:
      sibling.close()
      closed.append(current_phase)

  # A separate callback between the scopes must not skip the next callback
  # by removing an earlier one while the collector walks gc.callbacks.
  next(sibling)
  gc.callbacks.append(close_sibling)
  try:
    node = _Node()
    weakref.finalize(node, lambda: results.append(_plain_import()))
    with epy.lazy_imports():
      del node
      armed = True
      gc.collect()
      armed = False
      after = _plain_import()
  finally:
    gc.callbacks.remove(close_sibling)
    sibling.close()

  assert closed == [phase]
  assert results == [json.dumps]
  assert isinstance(after, epy.lazy_imports_utils.LazyModule)


@pytest.mark.parametrize('phase', ['start', 'stop'])
def test_one_shot_gc_callback_preserves_lazy_imports(phase):
  results = []
  armed = False

  def one_shot(current_phase, _):
    if armed and current_phase == phase:
      gc.callbacks.remove(one_shot)

  gc.callbacks.append(one_shot)
  try:
    node = _Node()
    weakref.finalize(node, lambda: results.append(_plain_import()))
    with epy.lazy_imports():
      del node
      armed = True
      gc.collect()
      armed = False
      after = _plain_import()
    assert one_shot not in gc.callbacks
  finally:
    if one_shot in gc.callbacks:
      gc.callbacks.remove(one_shot)

  assert results == [json.dumps]
  assert isinstance(after, epy.lazy_imports_utils.LazyModule)
