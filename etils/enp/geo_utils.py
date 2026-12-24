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

"""Common geometric utils."""

from __future__ import annotations

from etils.enp import checking
from etils.enp import compat
from etils.enp import numpy_utils
from etils.enp.typing import FloatArray


@checking.check_and_normalize_arrays(strict=False)
def batch_dot(
    x0: FloatArray['... n'],  # pyrefly: ignore[not-a-type]
    x1: FloatArray['... n'],  # pyrefly: ignore[not-a-type]
    *,
    keepdims: bool = False,
    xnp: numpy_utils.NpModule = ...,
) -> FloatArray['... 1?']:  # pyrefly: ignore[not-a-type]
  """Dot product on the last dimension, with broadcasting support.

  Contrary to `np.dot`, the behavior is consistent for 1-dim vs n-dim (while
  dot act as matmul).
  First dimensions are always broadcasted.

  Args:
    x0: Vector array
    x1: Vector array
    keepdims: If True, returns `FloatArray['... 1']`
    xnp: Numpy module to use

  Returns:
    The dot product along the last axis.
  """
  # Weirdly, this doesn't seem np has a native ops for this:
  # * `np.dot`: 1-D vs 2-D behave differently
  # * `np.matmul`: Different op (`kj,jn` vs `...k,...k`)
  # * `np.tensordot`: Weird broadcasting
  # * `np.inner`: Weird broadcasting
  y = xnp.einsum('...m,...m->...', x0, x1)
  return y[..., None] if keepdims else y


@checking.check_and_normalize_arrays(strict=False)
def angle_between(
    x0: FloatArray[..., 3],  # pyrefly: ignore[not-a-type]
    x1: FloatArray[..., 3],  # pyrefly: ignore[not-a-type]
    *,
    keepdims: bool = False,
    xnp: numpy_utils.NpModule = ...,
) -> FloatArray['... 1?']:  # pyrefly: ignore[not-a-type]
  """Compute angle between 2 vectors, unsigned."""

  # The angle is unchanged by positive scaling. Bound both products before
  # squaring the cross product in norm, even for low-precision inputs.
  def rescale(x):
    reduce_max = xnp.amax if numpy_utils.lazy.is_torch_xnp(xnp) else xnp.max
    scale = reduce_max(xnp.abs(x), axis=-1, keepdims=True)
    return x / xnp.where(scale == 0, xnp.ones_like(scale), scale)

  x0, x1 = rescale(x0), rescale(x1)
  a0 = compat.norm(xnp.cross(x0, x1), axis=-1, keepdims=keepdims)
  a1 = batch_dot(x0, x1, keepdims=keepdims)
  angle = xnp.arctan2(a0, a1)
  return angle


@checking.check_and_normalize_arrays(strict=False)
def project_onto_vector(
    u: FloatArray[..., 3],  # pyrefly: ignore[not-a-type]
    v: FloatArray[..., 3],  # pyrefly: ignore[not-a-type]
) -> FloatArray[..., 3]:  # pyrefly: ignore[not-a-type]
  """Project `u` onto `v`."""
  return (
      batch_dot(u, v, keepdims=True)
      / compat.norm(v, axis=-1, keepdims=True) ** 2
      * v
  )


@checking.check_and_normalize_arrays(strict=False)
def project_onto_plane(
    u: FloatArray[..., 3],  # pyrefly: ignore[not-a-type]
    n: FloatArray[..., 3],  # pyrefly: ignore[not-a-type]
) -> FloatArray[..., 3]:  # pyrefly: ignore[not-a-type]
  """Project `u` onto the plane `n` (orthogonal vector)."""
  return u - project_onto_vector(u, n)
