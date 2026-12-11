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

"""Shared test helpers for thread-local import override tests."""

from __future__ import annotations

from collections.abc import Callable, Iterator
import contextlib
import importlib
import pathlib
import sys
import threading
import typing
from typing import Any

if typing.TYPE_CHECKING:
  import pytest


@contextlib.contextmanager
def hold_context_in_sibling_thread(
    context_factory: Callable[[], contextlib.AbstractContextManager[Any]],
) -> Iterator[None]:
  """Holds `context_factory()` open on a sibling thread for the block."""
  entered = threading.Event()
  release = threading.Event()
  errors: list[BaseException] = []

  def _sibling():
    try:
      with context_factory():
        entered.set()
        assert release.wait(timeout=5)
    # Forward worker-thread failures to the main test thread.
    except BaseException as exc:  # pylint: disable=broad-exception-caught
      errors.append(exc)

  thread = threading.Thread(target=_sibling)
  thread.start()
  try:
    assert entered.wait(timeout=5)
    yield
  finally:
    release.set()
    thread.join(timeout=5)
  assert not errors


@contextlib.contextmanager
def temp_package(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    pkg_name: str,
) -> Iterator[str]:
  """Creates an uncached package with a relative import and cleans up."""
  pkg_dir = tmp_path / pkg_name
  pkg_dir.mkdir()
  (pkg_dir / '__init__.py').write_text('')
  (pkg_dir / 'leaf.py').write_text('VALUE = 41\n')
  (pkg_dir / 'sub.py').write_text(
      'from . import leaf\nVALUE = leaf.VALUE + 1\n'
  )
  monkeypatch.syspath_prepend(str(tmp_path))
  importlib.invalidate_caches()
  for mod_name in list(sys.modules):
    if mod_name == pkg_name or mod_name.startswith(f'{pkg_name}.'):
      sys.modules.pop(mod_name, None)
  try:
    yield pkg_name
  finally:
    for mod_name in list(sys.modules):
      if mod_name == pkg_name or mod_name.startswith(f'{pkg_name}.'):
        sys.modules.pop(mod_name, None)
    importlib.invalidate_caches()
