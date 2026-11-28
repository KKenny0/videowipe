# ADR 0001 · Layered module boundaries

**Status** Accepted

## Context

The SDK, CLI, and local web app share the cleanup pipeline. Local imports
can defer dependencies until a request runs, so an import smoke test alone
can miss a cycle. The web adapter also reads private engine state, which
couples changes in the engine to HTTP handlers.

## Decision

Keep a directed acyclic dependency graph within `src/videowipe/`. Adapters
depend on the engine or the contracts they consume, and orchestration
depends on modules that own planning, detection, and execution.

- `errors` owns SDK exceptions and has no internal imports. `api` owns SDK
  request, result, progress, and cancellation contracts and depends only on
  `errors` internally.
- `plan` owns the persisted `WipePlan` contract, validation, and deterministic
  mask projection. Its target internal dependency is `errors`. `planning`
  owns Clean Planning and the Clean Plan Draft, using detection evidence to
  produce a plan.
- `detect` owns detection and mask evidence. `models` owns neural-network
  definitions. `backends` loads inference runtimes. `inpainters` consumes plans
  through their execution masks and owns inpainting and prediction caching.
- `engine` owns SDK orchestration. `tasks` runs video-processing jobs.
  `cli`, `propainter_wipe`, and `server` own their respective user-facing
  entry points. The web adapter uses explicit engine interfaces.

Keep one source of truth (SSOT) per contract. Plan validation, persistence,
and mask projection live with `WipePlan`. Adapters call the owner when they
need those operations. Design deep modules so a small interface hides
details such as review refinement, frame processing, or cache identity
from its callers.

Enforce the boundaries with Ruff and static architecture tests in
`make check` and CI. Tests scan local and type-only imports. Temporary
exceptions have explicit phase owners and can only be removed as the work
lands. The [refactoring tracker](../architecture/REFACTORING_PROGRESS.md)
records those exceptions and their removal gates.

Delete internal legacy code once callers, packaging, and persisted data
dependencies have been checked. Public deprecations require a documented
replacement and a compatibility window before removal. Preserve the
package exports, CLI contracts, and readers for existing persisted formats
through the refactor.

## Consequences

Changes that introduce a reverse dependency must go through the owning
module's interface. The single current import cycle remains visible until
Phase 3. AST checks cover static imports and recognizable calls and member
access. Runtime behavior and format compatibility are covered by the
functional suite.
