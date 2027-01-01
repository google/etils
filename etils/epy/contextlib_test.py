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

"""Tests for contextlib."""

from __future__ import annotations

import contextlib
import copy
import dataclasses
from typing import Iterable

from etils import epy
import pytest


@dataclasses.dataclass
class A(epy.ContextManager):
  x: int
  state: list[str] = dataclasses.field(default_factory=list)

  def __contextmanager__(self) -> Iterable[A]:
    self.state.append(f'start:{self.x}')
    yield self
    self.state.append(f'end:{self.x}')


@dataclasses.dataclass(frozen=True)
class AFrozen(epy.ContextManager):
  x: int
  state: list[str] = dataclasses.field(default_factory=list)

  def __contextmanager__(self) -> Iterable[AFrozen]:
    self.state.append(f'start:{self.x}')
    yield self
    self.state.append(f'end:{self.x}')


@pytest.mark.parametrize('cls', [A, AFrozen])
def test_contextmanager(cls: type[A]):
  with cls(1) as a1:
    assert a1.x == 1

    # Different instances can be nested (and don't share state)
    with cls(2) as a2:
      assert a2.x == 2

    assert a1.state == ['start:1']
    assert a2.state == ['start:2', 'end:2']
  assert a1.state == ['start:1', 'end:1']

  # CM can be re-openned (after being closed)
  with a1 as a11:
    assert a11.x == 1
    assert a1.state == ['start:1', 'end:1', 'start:1']

  assert a1.state == ['start:1', 'end:1', 'start:1', 'end:1']


def test_exitstack():
  a1 = A(1)
  a2 = A(2)

  assert a1.state == []  # pylint: disable=g-explicit-bool-comparison
  assert a2.state == []  # pylint: disable=g-explicit-bool-comparison
  with epy.ExitStack([a1, a2]) as stack:
    assert isinstance(stack, contextlib.ExitStack)
    assert a1.state == ['start:1']
    assert a2.state == ['start:2']

  assert a1.state == ['start:1', 'end:1']
  assert a2.state == ['start:2', 'end:2']


def test_nested_instance_closes_each_scope():
  cm = A(1)
  with cm:
    with cm:
      assert cm.state == ['start:1', 'start:1']
    assert cm.state == ['start:1', 'start:1', 'end:1']
  assert cm.state == ['start:1', 'start:1', 'end:1', 'end:1']


@pytest.mark.parametrize('copy_while_active', [False, True])
def test_shallow_copy_exits_independently(copy_while_active):
  original = A(1)
  with original:
    pass
  if not copy_while_active:
    other = copy.copy(original)
  with contextlib.ExitStack() as first, contextlib.ExitStack() as second:
    first.enter_context(original)
    if copy_while_active:
      other = copy.copy(original)
    other.x = 2
    second.enter_context(other)
    first.close()
    assert original.state[-1] == 'end:1'
  assert original.state[-1] == 'end:2'
  # After exiting, the copy should not retain an uncopyable generator.
  assert copy.deepcopy(other) == other
