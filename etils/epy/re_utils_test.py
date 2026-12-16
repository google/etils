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

"""Test."""

from etils import epy


def test_match():
  assert epy.reverse_fstring(
      '/home/{user}/projects/{project}',
      '/home/conchylicultor/projects/my-menhir',
  ) == {
      'user': 'conchylicultor',
      'project': 'my-menhir',
  }
  assert (
      epy.reverse_fstring(
          '/home/{user}/projects/{project}', '/home/conchylicultor/projects/'
      )
      is None
  )  # Empty `{project}` not supported
  assert epy.reverse_fstring(
      '/home/{user}/projects/{project}',
      '/home/user-projects/'
  ) is None


def test_literals_are_not_regex():
  assert epy.reverse_fstring('f({x})', 'f(1)') == {'x': '1'}
  assert epy.reverse_fstring('{a}+{b}', '1+2') == {'a': '1', 'b': '2'}
  assert epy.reverse_fstring('[{a}]', '[7]') == {'a': '7'}
  assert epy.reverse_fstring('*{a}', '*7') == {'a': '7'}
  assert epy.reverse_fstring('{a}|{b}', '1|2') == {'a': '1', 'b': '2'}
  assert epy.reverse_fstring('{a}?', '7?') == {'a': '7'}
  assert epy.reverse_fstring('a\\{x}', 'a\\1') == {'x': '1'}
  assert epy.reverse_fstring('^{a}$', '^7$') == {'a': '7'}


def test_dot_only_matches_a_dot():
  assert epy.reverse_fstring('{name}.txt', 'a.txt') == {'name': 'a'}
  assert epy.reverse_fstring('{name}.txt', 'aXtxt') is None
  assert epy.reverse_fstring('v1.2/{x}', 'v1X2/3') is None


def test_escaped_braces_are_literal():
  assert epy.reverse_fstring('{{x}}', '{x}') == {}
  assert epy.reverse_fstring('{{x}}', 'x') is None
  assert epy.reverse_fstring('{{{a}}}', '{1}') == {'a': '1'}
  assert epy.reverse_fstring('a{{b}}c{d}', 'a{b}c7') == {'d': '7'}


def test_repeated_name_must_match_the_same_text():
  assert epy.reverse_fstring('{x}-{x}', 'a-a') == {'x': 'a'}
  assert epy.reverse_fstring('{x}-{x}', 'a-b') is None
  assert epy.reverse_fstring('{x}/{y}/{x}', 'a/b/a') == {'x': 'a', 'y': 'b'}

