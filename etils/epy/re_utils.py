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

"""Re utils."""

import functools
import re


def reverse_fstring(pattern: str, string: str) -> dict[str, str] | None:
  """Reverse f-string.

  Example:

  ```python
  epy.reverse_fstring(
      '/home/{user}/projects/{project}',
      '/home/conchylicultor/projects/menhir'
  ) == {
      'user': 'conchylicultor',
      'project': 'menhir',
  }
  ```

  Args:
    pattern: The f-string pattern (can only contained named group)
    string: The string to search

  Returns:
    The extracted info
  """
  compiled_pattern = _pattern_cache(pattern)
  if m := compiled_pattern.fullmatch(string):
    return m.groupdict()
  else:
    return None


@functools.cache
def _pattern_cache(pattern: str) -> re.Pattern[str]:
  # Only the `{name}` fields are regex groups. The rest of the pattern is
  # literal text, so characters like `.`, `(` or `+` must not be interpreted.
  # As in f-strings, `{{` and `}}` stand for a literal brace. A name that
  # appears again must match the same text as its first occurrence.
  parts = re.split(r'(\{\{|\}\}|\{\w+\})', pattern)
  seen = set()
  regex = []
  for part in parts:
    if part in ('{{', '}}'):
      regex.append(re.escape(part[0]))
    elif re.fullmatch(r'\{\w+\}', part):
      name = part[1:-1]
      if name in seen:
        regex.append(f'(?P={name})')
      else:
        seen.add(name)
        regex.append(f'(?P<{name}>.+)')
    else:
      regex.append(re.escape(part))
  return re.compile(''.join(regex))
