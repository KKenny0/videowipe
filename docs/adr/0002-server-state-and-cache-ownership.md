# ADR 0002 · Server state and cache ownership

**Status** Accepted

## Context

The local HTTP app coordinates detection, review, trial playback, and full
cleanup. Each step can update the same task, and a server restart can recover
its most recent manifest. Tests and embedded callers need to run more than
one app in the same process with independent execution slots and data roots.

## Decision

`create_app()` creates a `CleanupService` with its own `JobStore` and lazily
constructed clean-mode `WipeEngine`. Callers can inject a jobs directory,
store, or engine. An explicit directory governs the app's job creation,
recovery, and media containment. With an injected store and no explicit
directory, the service uses that store's resolver. The module-level ASGI app
and compatibility functions in `jobs.py` share the default store, whose
resolver reads `_config.get_jobs_dir()` at call time.

`JobStore` owns the registry and current execution slot. It publishes and
recovers the last-job manifest. Each `Job` composes `ReviewState` for candidate and review decisions,
`TrialState` for trial requests and successful clips, `ResultState` for full
exports and review marks, and `JobRuntime` for workflow progress and live
coordination. The job still reads and writes the flat schema-v1 manifest,
including job-relative paths and source validation. The HTTP snapshot
retains its existing fields and values.

While holding the job's reentrant lock, worker launch takes an explicit,
deep copy of rollbackable state. A failed launch restores that state,
restores the prior cancellation-token reference, and saves the manifest.
It releases the execution slot if this launch acquired it. The job lock,
media lock, active readers, and playback leases retain their identity.
A review already saved before an ordinary confirm or trial launch remains
available for another attempt.

`app.py` adapts HTTP requests, responses, streaming, and errors.
`service.py` coordinates review and execution through the public engine
interface. `app.py` also serves `web/index.html` and mounts the native
JavaScript modules, CSS, and logo under `/static/`. The files live in
`src/videowipe/web/` and ship in the wheel and sdist.
`schemas.py` owns Pydantic request validation and has no internal imports.
`review.py` compiles review decisions into plan edits. `media.py` validates
job containment and decodes source evidence. `trial_cache.py` validates
and evicts completed trial clips. The AST tests enforce the dependencies
among these modules and the public engine boundary.

## Cache ownership

Trial cache entries identify finished dual-view MP4 files by source,
effective tracks and masks, frame range, and runtime identity. The server
checks the file size, hash, dimensions, and frame count before reuse. It
limits entries and bytes per job and evicts only owned trial MP4s. The
current and last successful trial paths, active readers, and playback
leases protect files from eviction.

The inpainter owns prediction cache identity, validation, and admission
limits. It can reuse source-bound STTN crop predictions across review
revisions within a job. The service supplies the job's `predictions/`
directory and clears recognized owned files only while the job is idle.
Successful videos and user input remain outside prediction-cache ownership.

Both caches use job-scoped directories. Separate apps with separate jobs
roots also have independent cache data. Execution-slot locking is local
to each store in the current process.
