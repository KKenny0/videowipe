# VideoWipe refactoring progress

This tracker follows [ADR 0001](../adr/0001-layered-module-boundaries.md).
Update each phase status and its verification evidence when it lands.

| Phase | Scope | Status |
| --- | --- | --- |
| 1 | Lint & AST architecture gates, delete dead `core/`, initial ADR | Completed |
| 2 | Config & infra SSOT (`_config.py`, `_infra.py`), `weights.py` fixes, library logging | Pending |
| 3 | Break `plan` ↔ `planning` cycle, typed `SpatialSegment`, split `detect.py` into `detection/` | Pending |
| 4 | Invert `WipeEngine.run()` backbone, remove `tasks/` shell, update `AGENTS.md`, tighten `cli.py` | Pending |
| 5 | Decouple `server/` layers, `create_app` / `JobStore` factory, decompose `Job` state | Pending |
| 6 | Modularize local Web UI (`web/static/*` native ESM + CSS + logo asset) | Pending |
| 7 | Split `tests/test_boundaries.py` by domain, finalize AST architecture gates & CI checks | Pending |

## Debt ratchets

[The architecture tests](../../tests/test_architecture.py) hold the current
baseline. Delete an exception in the change that removes its last use.

- Phase 2 clears library `print()` debt in `detect`, `engine`,
  `inpainters.sttn`, `models.sttn`, `tasks.base`, and `weights`. The CLI and
  ProPainter command entry points retain their output.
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

The STTN hash input now follows the relocated spectral normalization
module. The cache identity incorporates implementation source bytes, so
previously cached predictions and trials are recomputed on demand. Stored
plan and job formats continue to use their existing readers.

Run `make check` for each phase. For mask-quality changes, compare generated
masks against the checked-in examples under `input/detext_examples/mask/`.
Record the commands, results, and skipped coverage when marking a phase
complete.
