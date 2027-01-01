# Execution Plan: Fix `epath.Path.resolve()` symlink resolution and `strict` handling

## Overview

- **Goal:** Make `epath.Path.resolve(strict=...)` resolve symlinks and honor `strict=True` for local OS paths, matching `pathlib.Path.resolve()` behavior.
- **Affected module:** `etils/epath` (`etils/epath/gpath.py`, `etils/epath/gpath_test.py`)
- **Non-goals:** Changing `resolve()` semantics for remote URI schemes (`gs://`, `s3://`, `az://`, `hf://`) or cross-platform `PurePath` subclasses (`WindowsGPath` on POSIX).

## Implementation Plan

### Phase 1: Fix `Path.resolve()` and add unit tests
- **1.1** Update `_GPath.resolve(self, strict: bool = False)` in `etils/epath/gpath.py` to delegate local OS paths (`self._uri_scheme is None and self._PATH is os.path`) to `pathlib.Path(self._path_str).resolve(strict=strict)`, while preserving `self._PATH.abspath(self._path_str)` fallback for URI schemes and cross-platform `PurePath` subclasses.
- **1.2** Add unit tests in `etils/epath/gpath_test.py` covering symlink resolution (`tmp_path` symlink -> target) and `strict=True` (`FileNotFoundError` on missing paths, success on existing paths).

### Phase 2: Verification & Self-Review
- **2.1** Run `pytest` on `etils/epath` (verifying `test_repr` and new `resolve` tests pass) and `etils/epy` / `etils/edc` regression tests.
- **2.2** Self-review diff for backward compatibility, style, and scope discipline.

## Risks

- Remote URI schemes (`gs://`, `s3://`, etc.) and cross-platform `WindowsGPath` on POSIX must not hit `pathlib.Path.resolve()` on local OS; guarded by `self._uri_scheme is None and self._PATH is os.path`.

## Progress

> Convention: `- [ ]` pending, `- [x]` done. Append ` — <commit sha>` when a step lands. Do not rename step titles.

### Phase 1: Fix Path.resolve() and add unit tests

- [x] 1.1 Update _GPath.resolve() to resolve symlinks and honor strict — 5d49880
- [x] 1.2 Add unit tests for symlink resolution and strict=True — 5d49880

### Phase 2: Verification & Self-Review

- [x] 2.1 Run pytest verification suite — 5d49880
- [x] 2.2 Complete code and backward-compatibility self-review — 5d49880
