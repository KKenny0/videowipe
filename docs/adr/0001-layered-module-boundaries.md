# ADR 0001 · Layered module boundaries

**Status** Accepted

## Context

The SDK, CLI, and local web app share the cleanup pipeline. Local imports
can defer dependencies until a request runs, so an import smoke test alone
can miss a cycle. Explicit engine interfaces let HTTP handlers request
review refinement, crop bands, and runtime identity without knowing how
the engine stores its state.

## Decision

Keep a directed acyclic dependency graph within `src/videowipe/`. Adapters
depend on the engine or the contracts they consume, and orchestration
depends on modules that own planning, detection, and execution.

- `errors` owns SDK exceptions and has no internal imports. `api` owns SDK
  request, result, progress, and cancellation contracts and depends only on
  `errors` internally.
- `_config` and `_infra` have no internal imports. `_media` owns shared video
  probing, sequential frame advancement (`skip_frames`), and mask I/O,
  with internal imports limited to `_config`,
  `_infra`, and `errors`.
- `plan` owns the persisted `WipePlan` contract, validation, and deterministic
  mask projection. It also imports only `_config`, `_infra`, and `errors`. `planning`
  owns Clean Planning and the Clean Plan Draft, using detection evidence to
  produce a plan.
- `detection` owns detection and mask evidence. `detect` re-exports detection
  members and preserves its existing `cv2` alias. `models` owns neural-network
  definitions. `backends` loads inference runtimes. `inpainters` consumes plans
  through their execution masks and owns inpainting and prediction caching.
- `engine` owns SDK orchestration and assembles jobs for the inpainters.
  `WipeEngine.run()` and the legacy `process()` API share `_execute()`,
  with per-request progress, cancellation, warnings, and artifact tracking.
  The former `tasks` package has been removed.
  `cli`, `propainter_wipe`, and `server` own their respective user-facing
  entry points. The web adapter uses explicit engine interfaces.

Keep one source of truth (SSOT) per contract. Plan validation, persistence,
and mask projection live with `WipePlan`. Adapters call the owner when they
need those operations. Design deep modules so a small interface hides
details such as review refinement, frame processing, or cache identity
from its callers.

Run Ruff and the static architecture tests with `make check` and CI.
The [architecture tests](../../tests/test_architecture.py) define allowed
import directions for every source module, including local and type-only
imports. Console `print()` is limited to the CLI, the ProPainter entry
point, and the interactive `WipeEngine._confirm_candidates` prompt.
The [refactoring tracker](../architecture/REFACTORING_PROGRESS.md) records
the removal of the temporary exceptions.

Delete internal legacy code once callers, packaging, and persisted data
dependencies have been checked. Public deprecations require a documented
replacement and a compatibility window before removal. Preserve the
package exports, CLI contracts, and readers for existing persisted formats
through the refactor.

## Consequences

Changes that introduce a reverse dependency must go through the owning
module's interface. AST checks enforce an acyclic package graph and reject
server imports from inpainters and access to private engine members.
They cover static imports and recognizable calls and member access.
The functional suite covers runtime behavior and format compatibility.
