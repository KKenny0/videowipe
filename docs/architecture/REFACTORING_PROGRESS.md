# VideoWipe refactoring progress

This tracker follows [ADR 0001](../adr/0001-layered-module-boundaries.md).
Update each phase status and its verification evidence when it lands.

| Phase | Scope | Status |
| --- | --- | --- |
| 1 | Lint & AST architecture gates, delete dead `core/`, initial ADR | Completed |
| 2 | Config & infra SSOT (`_config.py`, `_infra.py`), `weights.py` fixes, library logging | Completed |
| 3 | Break `plan` ↔ `planning` cycle, typed `SpatialSegment`, split `detect.py` into `detection/` | Completed |
| 4 | Unify engine execution, remove `tasks/`, decompose STTN, and share CLI flags | Completed |
| 5 | Decouple `server/` layers, `create_app` / `JobStore` factory, decompose `Job` state | Completed |
| 6 | Modularize local Web UI (`web/static/*` native ESM + CSS + logo asset) | Completed |
| 7 | Split `tests/test_boundaries.py` by domain, finalize AST architecture gates & CI checks | Pending |

## Debt ratchets

[The architecture tests](../../tests/test_architecture.py) hold the current
baseline. Delete an exception in the change that removes its last use.

- Phase 2 removes the six-module library `print()` allowlist. The AST gate
  permits console output in the CLI, the ProPainter adapter, and
  `WipeEngine._confirm_candidates`. It also requires `_config` and `_infra`
  to have zero internal package imports.
- Phase 3 empties `ALLOWED_CYCLES`. The AST gate limits `plan` to
  `_config`, `_infra`, and `errors` within VideoWipe and keeps
  `detection` independent of planning and execution layers.
- Phase 4 empties both server coupling allowlists and deletes the `tasks/`
  forwarding layer. The AST gate rejects imports from that layer across
  `src/`, `tests/`, and `scripts/`. It also limits internal imports in
  `_media` to `_config`, `_infra`, and `errors`.
- Phase 5 prevents internal imports from `server.schemas`, limits
  `server.review` to `_config`, `errors`, and `plan`, and keeps the job,
  media, and trial-cache modules independent of the HTTP and workflow layers.

## Verification

Phase 1 adds Ruff and the AST fitness tests to the existing pytest gate.
The worktree passed Ruff, `python -m pytest -q`, and `make check` on Python
3.12. Pytest reported 460 passed and 6 skipped because PyTorch was absent.
The five architecture tests are included in that count. All 44 public
exports matched the original names and order. Nine injected AST
regressions were rejected in a local check.

In Phase 1, the STTN hash input follows the relocated spectral normalization
module. The cache identity incorporates implementation source bytes, so
previously cached predictions and trials are recomputed on demand. Stored
plan and job formats continue to use their existing readers.

Phase 2 centralizes runtime directory lookup, shared limits, file operations,
command splitting, and Gaussian mask feathering. The ONNX downloader fills
in all missing model and data files, publishes each completed download
atomically, and retains existing shards across retries. ProPainter accepts
`VIDEOWIPE_PROPAINTER_DIR` and the legacy `VIDEOWIPE_PROPINTER_DIR` alias.

On Apple Silicon with Python 3.12, `.venv/bin/python -m ruff check src/videowipe tests scripts`,
`.venv/bin/python -m pytest -q`, and `make check PYTHON=.venv/bin/python` passed.
Pytest reported 485 passed and 6 skipped because PyTorch was absent. The
download tests exercised missing shards and interrupted downloads with a stub.

Using the bundled videos, DBNet with the balanced preset, and OCR off, the
binary and feathered detection masks and sampled WipePlan execution masks
matched the pre-Phase 2 outputs byte for byte. Binary-mask IoU against the
checked-in masks was 0.182804 for `chinese1`, 0.302420 for `english1`, and
0.194516 for `others` in both runs. The WipePlan comparison used provisional
plans before temporal refinement.

Phase 3 passed `.venv/bin/python -m ruff check src/videowipe tests scripts`,
`.venv/bin/python -m pytest -q`, and `make check PYTHON=.venv/bin/python` on
Apple Silicon with Python 3.12.12 and OpenCV 4.14.0. Pytest reported 495
passed and 6 skipped because PyTorch was absent. All 44 public package
exports matched Phase 2 by name and order. New tests cover malformed
spatial segment JSON, including strict types and coordinate bounds.

Compared Phase 3 with Phase 2 (`9ec1dab`) using the same local
`ppocrv5_det_mob.onnx` weights, balanced detection, and OCR off. Binary
and feathered (radius 3) detection masks matched by SHA-256. IoU against
the checked-in PNGs remained 0.182804 for `chinese1`, 0.302420 for
`english1`, and 0.194516 for `others`.

For each video, the provisional v1, reviewed v2 with a protection region,
and temporally refined v3 plans produced byte-identical JSON and NPZ files.
Their serialized dictionaries, trial keys, union masks, and radius-3
execution masks matched, including all 1,629 frames for each plan version.
The comparison files were written under the system temporary directory.

Phase 4 passed `.venv/bin/python -m ruff check src/videowipe tests scripts`,
`.venv/bin/python -m pytest -q`, and `make check PYTHON=.venv/bin/python` on
Apple Silicon with Python 3.12.12. Pytest reported 498 passed and 6 skipped
because PyTorch was absent. All 44 public exports matched Phase 3 by name
and order. The `WipeEngine.process()` signature, parser flags and defaults,
and both processing subcommands' `--help` output matched Phase 3. Four
injected AST regressions were rejected, covering legacy imports,
`_media` layering, and both server coupling gates.

With ONNX Runtime 1.32.0 and the same local STTN weights, a synthetic
eight-frame clip produced byte-identical MP4s before and after Phase 4
for a full export and a five-frame trial with cold and warm prediction
caches. The timing and cache metric names and structured progress events
also matched. Both cache identities now hash the same implementation
files, so subsequent requests rebuild cache entries under the new keys.

Clean previews for `chinese1`, `english1`, and `others` used the same local
DBNet weights, balanced detection, and OCR off. The three finalized
`auto_mask.png` files matched Phase 3 byte for byte. IoU against the
checked-in masks, measured on nonzero pixels of the feathered previews,
was 0.425677, 0.528646, and 0.439807 respectively in both runs.

Phase 5 passed `.venv/bin/python -m ruff check src/videowipe tests scripts`,
`.venv/bin/python -m pytest -q`, and `make check PYTHON=.venv/bin/python` on
Apple Silicon with Python 3.12.12. Pytest reported 503 passed and 6 skipped
because PyTorch was absent.

Two factory-created apps independently uploaded, reported their current
job state, and served media under distinct jobs roots with distinct lazy
engines. A forced worker launch failure restored nested edits and the
prior token while retaining both locks and the playback bookkeeping.
The OpenAPI documents and representative trial key matched Phase 4.
With timestamps fixed, both versions wrote byte-identical schema-v1
manifests and produced matching snapshots when restoring completed jobs,
ready previews, and interrupted trials from each other's manifests.
See [ADR 0002](../adr/0002-server-state-and-cache-ownership.md).

Phase 6 passed `.venv/bin/python -m ruff check src/videowipe tests scripts`,
`.venv/bin/python -m pytest -q`, and `make check PYTHON=.venv/bin/python` on
Apple Silicon with Python 3.12.12. Pytest reported 517 passed and 6 skipped
because PyTorch was absent. All 14 tests in `tests/test_web_assets.py`
passed, covering HTML references, all six static responses and MIME types,
traversal rejection, DOM IDs, relative imports, and module syntax checks
under Node v24.16.0.

The entry HTML shrank from 112,205 to 8,555 bytes. The markup matched
byte for byte after accounting for the asset references and removed inline
blocks. All 177 Chinese JavaScript string and template literals matched
the original. The 12,435-byte PNG matched both original data URIs, and the
parsed CSS matched after removing the `.prototype` rules and normalizing
formatting. The OpenAPI schema matched Phase 5.

`.venv/bin/python -m build --outdir /tmp/videowipe-p6-dist` and
`.venv/bin/python scripts/verify_package.py /tmp/videowipe-p6-dist` exited
zero. The verifier reported 54 wheel entries and 83 sdist entries, with
all seven Web UI files present in both archives. These files matched the
worktree byte for byte. The isolated build used locally cached dependencies
and a temporary Git index for the untracked files. The temporary output
directory was removed.

Chrome loaded the six static assets from the local FastAPI server and
completed a smoke test with the test engine and a synthetic clip. The
flow covered theme persistence, upload and SSE, keyboard box edits and
undo, protection and mask controls, trial playback, export, marking an
issue, job restoration, cache clearing, and reset. The page reported no
JavaScript errors and made no external requests.

Run `make check` for each phase. For mask-quality changes, compare generated
masks against the checked-in examples under `input/detext_examples/mask/`.
Record the commands, results, and skipped coverage when marking a phase
complete.
