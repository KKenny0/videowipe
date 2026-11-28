# VideoWipe refactoring progress

This tracker follows [ADR 0001](../adr/0001-layered-module-boundaries.md).
Update each phase status and its verification evidence when it lands.

| Phase | Scope | Status |
| --- | --- | --- |
| 1 | Lint & AST architecture gates, delete dead `core/`, initial ADR | Completed |
| 2 | Config & infra SSOT (`_config.py`, `_infra.py`), `weights.py` fixes, library logging | Completed |
| 3 | Break `plan` ↔ `planning` cycle, typed `SpatialSegment`, split `detect.py` into `detection/` | Pending |
| 4 | Invert `WipeEngine.run()` backbone, remove `tasks/` shell, update `AGENTS.md`, tighten `cli.py` | Pending |
| 5 | Decouple `server/` layers, `create_app` / `JobStore` factory, decompose `Job` state | Pending |
| 6 | Modularize local Web UI (`web/static/*` native ESM + CSS + logo asset) | Pending |
| 7 | Split `tests/test_boundaries.py` by domain, finalize AST architecture gates & CI checks | Pending |

## Debt ratchets

[The architecture tests](../../tests/test_architecture.py) hold the current
baseline. Delete an exception in the change that removes its last use.

- Phase 2 removes the six-module library `print()` allowlist. The AST gate
  permits console output in the CLI, the ProPainter adapter, and
  `WipeEngine._confirm_candidates`. It also requires `_config` and `_infra`
  to have zero internal package imports.
- Phase 3 empties `ALLOWED_CYCLES` and removes the `plan → planning` layer
  exception. `planning` continues to consume the plan contract.
- Phase 4 removes the direct `server.app → inpainters.sttn.get_inpaint_mode`
  import.
- Phase 5 removes `server.app` access to `WipeEngine._refine_review` (1),
  `_task_impl` (4), and `_trial_identity` (2).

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

Run `make check` for each phase. For mask-quality changes, compare generated
masks against the checked-in examples under `input/detext_examples/mask/`.
Record the commands, results, and skipped coverage when marking a phase
complete.
