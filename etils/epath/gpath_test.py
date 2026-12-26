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

"""Tests for tensorflow_datasets.core.utils.gpath."""

from __future__ import annotations

import os
import pathlib
import random
import types
from unittest import mock

from etils import epath
from etils import epy
import pytest

_GCS_SCHEME = 'gs://'


# Test mock gpath on each backend
@pytest.fixture(
    params=[
        epath.backend.os_backend,
        epath.backend.fsspec_backend,
    ]
)
def gcs_mocked_path(tmp_path: pathlib.Path, request):
  """Fixture which patch the gfile API to redirect `gs://` calls."""
  backend = request.param  # SubRequest
  prefix_path = os.fspath(tmp_path) + '/'

  def _norm_path(path: str):
    return path.replace(_GCS_SCHEME, prefix_path)

  def _call(fn):
    def new_fn(_, p, **kwargs):
      return fn(_norm_path(p), **kwargs)

    return new_fn

  with epath.testing.mock_epath(
      open=lambda _, p, *args, **kwargs: backend.open(  # pylint: disable=g-long-lambda
          _norm_path(p), *args, **kwargs
      ),
      copy=lambda _, p1, p2, *args, **kwargs: backend.copy(  # pylint: disable=g-long-lambda
          _norm_path(p1), _norm_path(p2), **kwargs
      ),
      rename=lambda _, p1, p2, *args, **kwargs: backend.rename(  # pylint: disable=g-long-lambda
          _norm_path(p1), _norm_path(p2), **kwargs
      ),
      replace=lambda _, p1, p2, *args, **kwargs: backend.replace(  # pylint: disable=g-long-lambda
          _norm_path(p1), _norm_path(p2), **kwargs
      ),
      exists=_call(backend.exists),
      glob=_call(backend.glob),
      isdir=_call(backend.isdir),
      listdir=_call(backend.listdir),
      makedirs=_call(backend.makedirs),
      mkdir=_call(backend.mkdir),
      remove=_call(backend.remove),
      rmtree=_call(backend.rmtree),
      walk=_call(backend.walk),
      # Mock _is_tf_installed in order not to default to tf_backend:
  ), mock.patch.object(epath.gpath, '_is_tf_installed', return_value=False):
    yield tmp_path


def test_repr_gcs():
  path = epath.Path('gs://bucket/dir')
  assert isinstance(path, epath.Path)
  assert repr(path) == f"PosixGPath('{_GCS_SCHEME}bucket/dir')"
  assert str(path) == f'{_GCS_SCHEME}bucket/dir'
  assert os.fspath(path) == f'{_GCS_SCHEME}bucket/dir'
  assert path.as_uri() == 'gs://bucket/dir'

  path = path.parent / 'some/other/file.json'
  assert isinstance(path, epath.Path)
  assert os.fspath(path) == f'{_GCS_SCHEME}bucket/some/other/file.json'

  path = epath.Path(path, 'other')
  assert isinstance(path, epath.Path)
  assert os.fspath(path) == f'{_GCS_SCHEME}bucket/some/other/file.json/other'


def test_repr_s3():
  path = epath.Path('s3://bucket/dir')
  assert isinstance(path, epath.Path)
  assert repr(path) == "PosixGPath('s3://bucket/dir')"
  assert str(path) == 's3://bucket/dir'
  assert os.fspath(path) == 's3://bucket/dir'
  assert path.as_uri() == 's3://bucket/dir'

  path = path.parent / 'some/other/file.json'
  assert isinstance(path, epath.Path)
  assert os.fspath(path) == 's3://bucket/some/other/file.json'

  path = epath.Path(path, 'other')
  assert isinstance(path, epath.Path)
  assert os.fspath(path) == 's3://bucket/some/other/file.json/other'


def test_repr_windows():
  path = epath.gpath.WindowsGPath('C:\\Program Files\\Directory')
  assert isinstance(path, epath.gpath.WindowsGPath)
  assert str(path) == 'C:\\Program Files\\Directory'
  assert os.fspath(path) == 'C:\\Program Files\\Directory'
  assert path.as_uri() == 'file:///C:/Program%20Files/Directory'

  path = path.parent / 'other/file.json'
  assert isinstance(path, epath.gpath.WindowsGPath)
  assert os.fspath(path) == 'C:\\Program Files\\other\\file.json'


@pytest.mark.parametrize(
    'parts',
    [
        (),  # No args
        ('.',),
        ('~',),
        ('relative/path',),
        ('/tmp/to/something',),
        (
            '/tmp/to',
            'something',
        ),
        (
            pathlib.Path('/tmp/to'),
            'something',
        ),
        ('~/to/something',),
    ],
)
def test_repr(parts):
  path = pathlib.Path(*parts)
  gpath = epath.Path(*parts)
  assert isinstance(gpath, epath.Path)
  assert str(gpath) == str(path)
  assert os.fspath(gpath) == os.fspath(path)

  assert gpath == path
  assert str(gpath.resolve()) == str(path.resolve())
  assert str(gpath.expanduser()) == str(path.expanduser())
  assert isinstance(gpath.resolve(), epath.Path)
  assert isinstance(gpath.expanduser(), epath.Path)


# pylint: disable=redefined-outer-name


def test_gcs(gcs_mocked_path: pathlib.Path):
  # mkdir()
  gpath = epath.Path(f'{_GCS_SCHEME}bucket/dir')
  gcs_mocked_path = gcs_mocked_path.joinpath('bucket/dir')
  assert not gpath.exists()
  gpath.mkdir(parents=True)

  # exists()
  assert gpath.exists()
  assert gcs_mocked_path.exists()

  # is_dir()
  assert gpath.is_dir()
  assert gcs_mocked_path.is_dir()

  gpath /= 'some_file.txt'
  gcs_mocked_path /= 'some_file.txt'

  # touch()
  assert not gpath.exists()
  gpath.touch()
  assert gpath.exists()
  assert gcs_mocked_path.exists()

  # is_file()
  assert gpath.is_file()
  assert gcs_mocked_path.is_file()

  # iterdir()
  gpath = gpath.parent
  gcs_mocked_path = gcs_mocked_path.parent
  assert list(gpath.iterdir()) == [
      epath.Path('gs://bucket/dir/some_file.txt'),
  ]

  assert isinstance(gpath, epath.Path)
  assert not isinstance(gcs_mocked_path, epath.Path)


def test_open(gcs_mocked_path: pathlib.Path):
  files = [
      'foo.py',
      'bar.py',
      'foo_bar.py',
      'dataset.json',
      'dataset_info.json',
      'readme.md',
  ]
  dataset_path = epath.Path('gs://bucket/dataset')

  dataset_path.mkdir(parents=True)
  assert dataset_path.exists()

  with pytest.raises(ValueError, match='Only UTF-8 encoding supported.'):
    dataset_path.open('w', encoding='latin-1')

  # open()
  for file in files:
    with dataset_path.joinpath(file).open('w') as f:
      f.write(' ')

  # encoding argument
  with dataset_path.joinpath('foo.py').open('r', encoding='UTF-8') as f:
    f.read()

  # `+` mode broken in GFile
  with pytest.raises(ValueError, match='mode='):
    dataset_path.joinpath('foo.py').open('r+')

  # Only utf8 encoding supported (like tf.io.gfile)
  with pytest.raises(ValueError, match='encoding'):
    dataset_path.joinpath('foo.py').open(encoding='ascii')

  # iterdir()
  assert len(list(gcs_mocked_path.joinpath('bucket/dataset').iterdir())) == 6


@pytest.mark.usefixtures('gcs_mocked_path')
def test_touch():
  root_path = epath.Path('gs://bucket/')
  root_path.mkdir(parents=True)
  assert root_path.exists()

  # File don't exists, touch create it
  file_path = root_path / 'test.txt'
  assert not file_path.exists()
  file_path.touch()
  assert file_path.exists()
  assert (
      file_path.read_text() == ''  # pylint: disable=g-explicit-bool-comparison
  )  # File content is empty

  file_path.write_text('Some content')
  file_path.touch()  # Should be a no-op
  assert file_path.read_text() == 'Some content'  # Content still exists

  with pytest.raises(FileExistsError):
    file_path.touch(exist_ok=False)


@pytest.mark.usefixtures('gcs_mocked_path')
def test_read_write():
  gpath = epath.Path('gs://file.txt')

  with gpath.open('w') as f:
    f.write('abcd')

  with gpath.open('r') as f:
    assert f.read() == 'abcd'

  gpath.write_text('def')
  assert gpath.read_text() == 'def'

  with gpath.open('wb') as f:
    f.write(b'ghi')

  with gpath.open('rb') as f:
    assert f.read() == b'ghi'

  gpath.write_bytes(b'def')
  assert gpath.read_bytes() == b'def'


@pytest.mark.usefixtures('gcs_mocked_path')
def test_unlink():
  path = epath.Path('gs://bucket')
  path.mkdir()

  path = path / 'text.txt'

  with pytest.raises(FileNotFoundError):
    path.unlink()

  path.unlink(missing_ok=True)  # no-op if missing_ok=True

  path.touch()  # Path created
  assert path.exists()
  path.unlink()  # Path deleted
  assert not path.exists()


@pytest.mark.usefixtures('gcs_mocked_path')
def test_rmtree():
  path = epath.Path('gs://bucket/a')
  path.joinpath('sub_folder/sub_folder').mkdir(parents=True)
  path.joinpath('sub_folder/other').mkdir(parents=True)
  path.joinpath('another_subfolder').mkdir(parents=True)

  assert path.exists()
  path.rmtree()
  assert not path.exists()

  with pytest.raises(FileNotFoundError):
    path.rmtree()

  path.rmtree(missing_ok=True)  # no-op if missing_ok=True


def test_mkdir(gcs_mocked_path: pathlib.Path):
  g_path = epath.Path('gs://bucket')
  assert not g_path.exists()

  g_path.mkdir()
  assert g_path.exists()

  with pytest.raises(FileExistsError, match='exists'):
    g_path.mkdir()

  assert gcs_mocked_path.joinpath('bucket').exists()


def test_rename(gcs_mocked_path: pathlib.Path):
  src_path = epath.Path('gs://foo.py')
  src_path.write_text(' ')

  assert gcs_mocked_path.joinpath('foo.py').exists()

  src_path.rename('gs://bar.py')

  assert not gcs_mocked_path.joinpath('foo.py').exists()
  assert gcs_mocked_path.joinpath('bar.py').exists()

  file_name = lambda l: l.name
  assert sorted(list(map(file_name, gcs_mocked_path.iterdir()))) == ['bar.py']


def test_replace(tmp_path: pathlib.Path):
  file_path = epath.Path(os.path.join(tmp_path, 'tfds.py'))
  file_path.write_text('tfds')

  file_path.replace(os.path.join(tmp_path, 'tfds-dataset.py'))

  assert not tmp_path.joinpath('tfds.py').exists()
  assert tmp_path.joinpath('tfds-dataset.py').exists()
  assert tmp_path.joinpath('tfds-dataset.py').read_text() == 'tfds'

  mnist_path = epath.Path(tmp_path / 'mnist.py')
  mnist_path.write_text('mnist')

  mnist_path.replace(tmp_path / 'mnist-100.py')

  assert not tmp_path.joinpath('mnist.py').exists()
  assert tmp_path.joinpath('mnist-100.py').exists()
  assert tmp_path.joinpath('mnist-100.py').read_text() == 'mnist'

  assert len(list(tmp_path.iterdir())) == 2

  assert sorted(epath.Path(tmp_path).iterdir()) == [
      tmp_path / 'mnist-100.py',
      tmp_path / 'tfds-dataset.py',
  ]


@pytest.mark.usefixtures('gcs_mocked_path')
def test_copy():
  src_path = epath.Path('gs://foo.py')
  src_path.write_text('abc')

  assert not src_path.parent.joinpath('bar.py').exists()
  assert not src_path.parent.joinpath('bar2.py').exists()

  src_path.copy('gs://bar.py')
  src_path.copy(epath.Path('gs://bar2.py'))

  assert src_path.exists()
  assert src_path.parent.joinpath('bar.py').read_text() == 'abc'
  assert src_path.parent.joinpath('bar2.py').read_text() == 'abc'


def test_format():
  template_path = epath.Path('/home/{user}/foo.py')
  template_path = template_path.format(user='adibou')
  assert template_path == epath.Path('/home/adibou/foo.py')


def test_rglob():
  with pytest.raises(NotImplementedError, match='Recursive'):
    list(epath.Path('/tmp/nonexisting/test').rglob('img.jpg'))

  with pytest.raises(NotImplementedError, match='Recursive'):
    list(epath.Path('/tmp/nonexisting/test').glob('folder/**/img.jpg'))


def test_walk(gcs_mocked_path: pathlib.Path):
  root_path = epath.Path(gcs_mocked_path)
  result = list((root_path / '/nonexisting/test').walk())
  assert len(result) == 0  # pylint: disable=g-explicit-length-test

  subdir = root_path / 'subdir'
  subdir.mkdir()
  (root_path / '001').touch()
  (root_path / '002').touch()
  (root_path / '003').touch()

  result = list(root_path.walk(top_down=True))
  assert [(p, set(dirs), set(files)) for p, dirs, files in result] == [
      (root_path, {'subdir'}, {'003', '002', '001'}),
      (subdir, set(), set()),
  ]


def test_default():
  path = epath.Path()
  assert isinstance(path, epath.Path)
  assert os.fspath(path) == '.'
  assert path == epath.Path('.')

  path = epath.Path('a/x', 'y', 'z')
  assert isinstance(path, epath.Path)
  assert os.fspath(path) == 'a/x/y/z'
  assert path == epath.Path('a/x/y/z')


def test_use_backend():
  gs_path = epath.Path('gs://tfds-data/datasets')
  loc_path = epath.Path('/local/tfds-data/datasets')

  gs_backend = epath.backend.tf_backend  # pylint: disable=unused-variable
  loc_backend = epath.backend.os_backend  # pylint: disable=unused-variable
  with mock.patch.object(epath.gpath, '_is_tf_installed', return_value=True):
    with mock.patch.object(
        epath.gpath, '_is_zonal_gcs_bucket', return_value=False
    ):
      assert epath.gpath._get_backend(gs_path, gs_path) == gs_backend
    with mock.patch.object(
        epath.gpath, '_is_zonal_gcs_bucket', return_value=True
    ):
      assert (
          epath.gpath._get_backend(gs_path, gs_path)
          == epath.backend.fsspec_backend
      )
  with mock.patch.object(epath.gpath, '_is_tf_installed', return_value=False):
    assert (
        epath.gpath._get_backend(gs_path, gs_path)
        == epath.backend.fsspec_backend
    )

  assert epath.gpath._get_backend(gs_path, gs_path) == gs_backend  # pyrefly: ignore[bad-argument-type]
  assert epath.gpath._get_backend(gs_path, loc_path) == gs_backend  # pyrefly: ignore[bad-argument-type]
  assert epath.gpath._get_backend(loc_path, gs_path) == gs_backend  # pyrefly: ignore[bad-argument-type]
  assert epath.gpath._get_backend(loc_path, loc_path) == loc_backend  # pyrefly: ignore[bad-argument-type]


@epy.testing.non_hermetic
def test_public_access():
  # Test a public bucket
  p = epath.Path('gs://tfds-data/datasets')
  assert p.exists()


def test_relative_to():
  path = epath.Path('gs://bucket/dir/subdir')
  assert path.relative_to(path) == epath.Path('.')
  assert path.relative_to('gs://bucket/dir') == epath.Path('subdir')
  with pytest.raises(ValueError, match='not in the subpath'):
    path.relative_to('gs://bucket/other-dir')


def test_equality_across_flavours():
  # URI paths are PosixGPath while local paths use the OS flavour; equality
  # and hashing compare the canonical string form across flavours (#820).
  gs_path = epath.Path('gs://bucket/dir/file.txt')
  assert gs_path.relative_to('gs://bucket/dir') == epath.Path('file.txt')
  assert gs_path.relative_to(gs_path) == epath.Path('.')
  assert epath.Path('gs://bucket/x') == epath.Path('/gs/bucket/x')
  assert hash(epath.Path('gs://bucket/x')) == hash(epath.Path('/gs/bucket/x'))
  assert epath.Path('gs://bucket/x') != epath.Path('gs://other/x')
  assert epath.Path('subdir') != epath.Path('other')


def test_equality_posix_backslash_filename_distinct():
  # On POSIX a backslash is a valid filename character, not a separator:
  # `reports/jan.csv` and a literal file named `reports\jan.csv` are
  # different paths and must not collide in sets or dicts.
  slash = epath.gpath.PosixGPath('reports/jan.csv')
  backslash = epath.gpath.PosixGPath('reports\\jan.csv')
  assert slash != backslash
  assert len({slash, backslash}) == 2
  # Windows paths still normalize `\\` separators cross-flavour.
  assert epath.gpath.WindowsGPath('reports\\jan.csv') == slash
  # A backslash in a URI object name is data, not a separator either.
  assert epath.Path('gs://bucket/a\\b') != epath.Path('gs://bucket/a/b')
  assert epath.gpath.PosixGPath('a/b\\c') != epath.gpath.PosixGPath('a/b/c')
  # Cross-flavour pair also hashes equal (set/dict interchangeability).
  assert hash(epath.gpath.WindowsGPath('reports\\jan.csv')) == hash(slash)
  # Documented limitation: the Windows local form split `\\` into segments
  # at parse time, so it reads as nested segments, not a backslash name.
  assert epath.gpath.WindowsGPath('\\gs\\bucket\\a\\b') == (
      epath.Path('gs://bucket/a/b')
  )
  # Bucket-less local form matches the empty-bucket URI on both flavours.
  assert epath.gpath.WindowsGPath('/gs') == epath.Path('gs://')
  assert hash(epath.gpath.WindowsGPath('/gs')) == hash(epath.Path('gs://'))


def _random_segments(rng: random.Random) -> list[str]:
  words = ['alpha', 'beta', 'dir', 'file.txt', 'x_1', 'deep']
  return [rng.choice(words) for _ in range(rng.randint(1, 4))]


def test_equality_properties_random_paths():
  rng = random.Random(820)
  for _ in range(200):
    segments = _random_segments(rng)
    posix_str = '/'.join(segments)
    windows_str = posix_str.replace('/', '\\')
    other_str = '/'.join(segments + ['other'])
    posix_path = epath.gpath.PosixGPath(posix_str)
    windows_path = epath.gpath.WindowsGPath(windows_str)
    other_path = epath.gpath.PosixGPath(other_str)
    # Cross-flavour equality, symmetry, and hash consistency.
    assert posix_path == windows_path == posix_path
    assert hash(posix_path) == hash(windows_path)
    assert len({posix_path, windows_path}) == 1
    assert {posix_path: 'v'}[windows_path] == 'v'
    # Reflexivity and inequality with a different canonical path.
    assert posix_path == posix_path
    assert posix_path != other_path != windows_path
    # Non-path operands are never equal.
    assert posix_path != posix_str
    assert posix_path != None  # noqa: E711
    assert posix_path != 42


def test_equality_properties_random_uri_paths():
  rng = random.Random(821)
  for _ in range(200):
    bucket = f'bucket{rng.randint(0, 9999)}'
    suffix = '/'.join(_random_segments(rng))
    uri_path = epath.Path(f'gs://{bucket}/{suffix}')
    local_posix = epath.gpath.PosixGPath(f'/gs/{bucket}/{suffix}')
    local_windows = epath.gpath.WindowsGPath(
        '\\gs\\' + bucket + '\\' + suffix.replace('/', '\\')
    )
    assert uri_path == local_posix == local_windows
    assert hash(uri_path) == hash(local_posix) == hash(local_windows)
    assert len({uri_path, local_posix, local_windows}) == 1


@pytest.mark.parametrize(
    'bucket,layout,expected',
    [
        ('zonal-bucket', types.SimpleNamespace(location_type='zone'), True),
        (
            'regional-bucket',
            types.SimpleNamespace(location_type='region'),
            False,
        ),
        ('error-bucket', RuntimeError('offline'), False),
        ('', None, False),
    ],
)
def test_is_zonal_gcs_bucket(
    bucket: str,
    layout: object,
    expected: bool,
    monkeypatch: pytest.MonkeyPatch,
):
  epath.gpath._is_zonal_gcs_bucket.cache_clear()

  def _get_layout(name: str):
    assert bucket and name == f'projects/_/buckets/{bucket}/storageLayout'
    if isinstance(layout, Exception):
      raise layout
    return layout

  client = types.SimpleNamespace(get_storage_layout=_get_layout)
  monkeypatch.setattr(
      epath.gpath, '_get_storage_control_client', lambda: client
  )
  try:
    assert epath.gpath._is_zonal_gcs_bucket(bucket) is expected
  finally:
    epath.gpath._is_zonal_gcs_bucket.cache_clear()
