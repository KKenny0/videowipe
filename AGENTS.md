# Agent Instructions

## Project Map

- `src/videowipe/` is the only supported package source.
- `src/videowipe/engine.py` owns the public `WipeEngine` and `remove_text` API. Both `run()` and `process()` use the same execution path.
- `src/videowipe/_config.py` owns shared settings and limits.
- `src/videowipe/_infra.py` owns shared file, command, and mask utilities.
- `src/videowipe/_media.py` owns shared video probing, sequential frame advancement, and mask I/O.
- `src/videowipe/backends.py` owns Torch and ONNX runtime loading.
- `src/videowipe/detection/` owns auto mask generation and review artifacts. `detect.py` is the compatibility facade.
- `src/videowipe/plan.py` owns persisted plans and mask projection. `planning.py` turns detection evidence into plan drafts.
- `src/videowipe/inpainters/` owns the inpainting protocol, registry, and STTN execution and prediction caching.
- `src/videowipe/models/` owns neural network definitions.
- `src/videowipe/server/` owns the local HTTP adapter and job lifecycle. For HTTP, workflow, and cache boundaries, see [ADR 0002](docs/adr/0002-server-state-and-cache-ownership.md).
- `src/videowipe/web/index.html` loads local modules, CSS, and the logo from `web/static/`.
- `src/videowipe/external.py` owns the external-model subprocess adapter
  (`run_external`, `ExternalModelError`) used by `--external-command`.
- `src/videowipe/ocr.py` owns optional RapidOCR text recognition.
- `src/videowipe/agent.py` owns optional local-agent candidate selection.
- `src/videowipe/weights.py` owns default-weight download from GitHub Releases.
- `scripts/` is for maintenance tooling only; scripts must import from `src/videowipe`.

## Boundaries

- Do not reintroduce root-level runtime packages such as `core/`, `model/`, or `demo.py`.
- The `tasks/` package was removed. Add orchestration to the engine and model execution to the inpainters.
- Keep generated artifacts, exported weights, inspection frames, and processed videos out of git.
- Do not expose CLI commands for placeholder tasks.
- Library code should raise exceptions. CLI code should translate exceptions into process exits.
- For import direction, console output, and the detection facade, see [ADR 0001](docs/adr/0001-layered-module-boundaries.md) and `tests/test_architecture.py`.

## Verification

- Run `make check` before handing off code changes.
- Put CLI, engine contract, inpainter registry, external adapter, detection, and weight tests in the corresponding `tests/test_*.py` modules. Shared synthetic media fixtures live in `tests/conftest.py`.
- For mask-quality changes, also compare generated masks against `input/detext_examples/mask/*.png`.

## Agent skills

### Issue tracker
Specs and tickets use GitHub Issues in KKenny0/videowipe.
See docs/agents/issue-tracker.md.

### Domain docs
Single-context: CONTEXT.md and docs/adr/.
See docs/agents/domain.md.
