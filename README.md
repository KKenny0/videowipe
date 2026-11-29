<p align="center">
  <img src="assets/logo.png" width="100" height="100" alt="VideoWipe logo">
</p>

<h1 align="center">VideoWipe</h1>

<p align="center">
  <strong>Remove hardcoded (burned-in) subtitles, watermarks, and logos from video locally.<br>Preview the detection first, then wipe. CLI, Docker, or a local web UI.</strong>
</p>

<p align="center">
  Auto-detect burn-in text · review each track · inpaint the background · keep the original audio.<br>
  Files stay on your machine. No cloud account.
</p>

<p align="center">
  <a href="https://github.com/KKenny0/videowipe/stargazers"><img src="https://img.shields.io/github/stars/KKenny0/videowipe?style=flat" alt="GitHub stars"></a>
  <a href="https://github.com/KKenny0/videowipe/releases"><img src="https://img.shields.io/github/v/release/KKenny0/videowipe" alt="Latest release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-GPL--3.0-blue.svg" alt="License: GPL-3.0"></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-blue.svg" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/Runs-locally-success.svg" alt="Runs locally">
  <img src="https://img.shields.io/badge/Docker-CPU%20%7C%20GPU-2496ED.svg" alt="Docker CPU and GPU">
</p>

<p align="center">
  <a href="README_CN.md">中文</a>
  ·
  <a href="https://kkenny0.github.io/videowipe/">Site</a>
  ·
  <a href="#quick-start">Quick start</a>
  ·
  <a href="#faq">FAQ</a>
  ·
  <a href="#docker">Docker</a>
</p>

---

## Development status

v0.12.0 decodes source frames sequentially to preserve their original ordinals during planning, subtitle boundary probes, and trials (#25, #22). Agent selection status and fallback source are reported in `WipeResult.agent_decision`, the CLI, and `agent_decision.json` (#24, #16). CI checks isolated wheel installs on macOS arm64 using `macos-15` (#23, #28). Windows fixes cover quoted command arguments and UTF-8 decoding in the Node check (#28).

The seven-phase internal refactor (#28) split detection into `detection/` modules and separated HTTP, workflow, and job state in `server/`, with `create_app()` and `JobStore`. The local UI loads zero-build `web/static/*` assets with the elephant eraser logo. The package import graph has zero cycles, and CI runs AST architecture tests and Ruff. The refactor preserves the public SDK exports (`videowipe.__all__`), CLI and HTTP OpenAPI contracts, and persisted `wipe_plan.json` (v1 to v3) and `job.json` (v1) formats.

Visual acceptance covers the reviewed clips. For #22, the user accepted the corrected Chinese output after AI self-review. Pixel-perfect reconstruction across arbitrary videos remains unverified. The original screenshot case still lacks source and output videos. The five-user study (#14) and end-to-end human and machine cost measurement (#15) remain open. CI did not re-verify the optional Torch/MPS export stack.

For maintenance or the next implementation task, start with [current work](NEXT_WORK.md). See the [historical delivery record](plans/PRODUCT_EXPERIENCE_DELIVERIES.md) and [diagnostic tools](scripts/QUALITY_DIAGNOSTICS.md). Verification results and known limitations are in the [v0.12.0 release notes](https://github.com/KKenny0/videowipe/releases/tag/v0.12.0).

## Remove hardcoded subtitles, watermarks, and logos locally

**VideoWipe** is a self-hosted **hardcoded subtitle remover** and **video delogo** tool. It finds **burned-in / burn-in text**, **watermarks**, **logos**, and **on-screen timestamps**, lets you **review** each track, then **inpaints** only the pixels you chose to erase.

People usually land here looking for:

- remove hardcoded subtitles from video / remove burned-in subtitles
- remove watermark from video / remove logo from video (delogo)
- local, offline, self-hosted video text removal (no upload)
- a scriptable alternative to online removers and one-click desktop apps

The cleaned MP4 keeps the **original audio track**.

If you want a Windows one-click desktop app, [video-subtitle-remover (VSR)](https://github.com/YaoFANGUK/video-subtitle-remover) is the established option. Use VideoWipe when you need to **see the detection before it erases**, run it **headless** (CLI, Docker, worker), or keep source files **off the cloud**.

> Not soft subtitles: VideoWipe does **not** strip `.srt` / `.ass` tracks. It removes text that is **burned into the picture**.

## Quick start

**Requirements:** Python 3.10+, and either ONNX Runtime or PyTorch. Model weights download automatically on first run to `~/.videowipe/weights/`.

VideoWipe is not on PyPI yet — install from source:

```bash
git clone https://github.com/KKenny0/videowipe.git
cd videowipe
pip install -e ".[onnx]"

# Auto-detect and remove hardcoded text overlays
videowipe clean input.mp4 -o result/
```

Prefer a browser UI (still local):

```bash
# Apple Silicon (M1/M2/M3/M4): automatic MPS
pip install -e ".[web,torch]"
# Other CPU environments
pip install -e ".[web,onnx]"
videowipe serve
# Open http://127.0.0.1:8000 — upload, preview tracks, download cleaned MP4
```

No Python? Use [Docker](#docker).

Optional extras: `.[torch]` (PyTorch), `.[ocr]` (OCR text recognition), `.[propainter]` (adapter deps only; model not bundled).

### Try a short cleanup first

**Choose targets → try 3 seconds → review the full result.**

![Cleanup workspace: video and processing area on the left, removable targets and protection controls on the right](pics/web-ui/workspace-review.jpg)

*Recorded development UI (Chinese interface). Orange marks the processing area. This screenshot shows the workflow, not a visual-quality acceptance result.*

1. **Choose what to remove.** Inspect target cards; leave anything you want to keep unchecked.
2. **Try a short section.** Use the suggested three-second window and compare the synchronized original and cleaned video. Adjust the targets or protect an area if needed.
3. **Process and review the whole video.** Check the suggested review windows and download the result. A good trial does not guarantee a good full video.

Edits are saved, and unchanged trials can be reused. See [workspace details](docs/cleanup-workspace.md) for recovery, protection, cache limits, and SDK options.

## Features

| | |
|--|--|
| **Hardcoded subtitle removal** | Burn-in / burned-in text, including multi-language clips |
| **Watermark, logo, timestamp cleanup** | Persistent corner marks and on-screen clocks |
| **Auto detection** | No hand-drawn mask required (you can still supply one) |
| **Preview before erase** | Review each track: remove or keep, with time ranges |
| **Local-first** | CLI, web UI, Docker, Python SDK — no cloud account |
| **Original audio preserved** | Cleaned video keeps the source soundtrack |
| **Multilingual detection** | Chinese, English, Korean, and more out of the box |
| **Pluggable quality** | Default STTN; optional [ProPainter](https://github.com/sczhou/ProPainter) or any external inpainting command |
| **Batch / embeddable** | Reuse one engine across many videos in your own worker |

## Demo

### Subtitle removal

| Before | After |
|--------|-------|
| <img src="pics/de-text/detext_9_ko_before.JPG" width="400" alt="Before: video frame with hardcoded Korean subtitle"> | <img src="pics/de-text/detext_9_ko_after.JPG" width="400" alt="After: VideoWipe removed hardcoded Korean subtitle"> |

<p align="center"><a href="http://www.seeprettyface.com/mp4/video-inpainting/detext_06.mp4">Watch sample video</a></p>

### Auto-detection (no manual mask)

Built-in detector finds text regions across multilingual content:

<p float="left">
  <img src="pics/detection/chinese1_detected.jpg" width="32%" alt="VideoWipe auto-detecting Chinese hardcoded subtitles">
  <img src="pics/detection/english1_detected.jpg" width="32%" alt="VideoWipe auto-detecting English hardcoded subtitles">
  <img src="pics/detection/others_detected.jpg" width="32%" alt="VideoWipe auto-detecting multilingual subtitles and watermark">
</p>

| Video | Candidates | Selected | Types |
|-------|-----------|----------|-------|
| Chinese drama | 4 | 2 | top subtitle, bottom subtitle |
| English clip | 2 | 2 | bottom subtitle |
| Music video (Korean + Burmese) | 7 | 5 | top watermark, bottom multilingual subtitles |

Tested with `--detect-mode balanced` (50 sampled frames). Green boxes show regions selected for cleanup.

### Local web UI

The workspace keeps video, target cards, and the next action together. Choose a
file, inspect an automatically recommended trial, then play and download the
full result in place. Target cards use the original frame where each target
was observed; the player also supports a paused original/result comparison.

## Who is it for?

VideoWipe is built for people who already know they want the burn-in gone, and do not want a black box to decide where.

- **Editors and archivists** cleaning private or archive footage before a recut (respect copyright and platform terms)
- **Self-hosters** who will not upload source video to an online remover
- **Developers** who need detect → review → inpaint as a local CLI, Docker job, or Python worker

It is a weaker fit if you want a Windows `.exe` with no install steps. That is VSR's job.

### Common use cases

- Remove **burned-in bottom subtitles** from drama, lecture, or language-study clips
- Clean a **corner logo / watermark** (delogo) before reuse
- Strip **on-screen timestamps** or platform chrome
- On multilingual videos, **preview first**, then remove only the tracks you care about
- Run **batch jobs** on a worker without a desktop display

## How it works

Three stages:

1. **Detection** — Sample frames, find text regions, group them into stable tracks over time (multilingual, no manual mask required).
2. **Planning** — Build a reviewable **WipePlan**: each track has type (subtitle / watermark / logo / timestamp), remove|keep action, time segments, and a precise mask.
3. **Inpainting** — Only remove-track masks are applied per frame; default **STTN** fills from neighboring frames. Optional external models (e.g. ProPainter) plug in for higher quality.

For example, `videowipe clean input.mp4 -o result/` runs this path through `WipeEngine`:

```text
Input video → detect text → build WipePlan → apply per-frame removal masks
            → inpaint with STTN → write cleaned MP4 with original audio
```

**The default CLI command continues straight to inpainting; it does not pause for review.** Choose how to review or supply the removal areas:

| Input / option | Execution path |
|----------------|----------------|
| `--preview` | Detect and save the plan and preview artifacts, then stop without loading the inpainting model. Edit the plan JSON before executing it. |
| `--plan plan/wipe_plan.json` | Load and validate the reviewed plan, then inpaint without rerunning automatic detection. |
| `--mask mask.png` | Skip automatic detection and planning; inpaint using the supplied mask. Mutually exclusive with `--plan`. |

For an interactive CLI selection before inpainting, use `--confirm`. The local web UI provides the choose → trial → full-result workflow shown above.

## VideoWipe vs alternatives

| | Online removers | [VSR](https://github.com/YaoFANGUK/video-subtitle-remover) | Hand masks (AE / Resolve) | **VideoWipe** |
|--|-----------------|------------------------------------------------------------|---------------------------|---------------|
| Privacy | Upload required | Local | Local | **Local** |
| Auto-detect burn-in text | Sometimes | Yes | Manual | **Yes** |
| Review before erase | Rare | Limited | Manual | **Yes (WipePlan / web UI)** |
| Headless / Docker / worker | No | Desktop GUI | Desktop | **CLI, Docker, Python** |
| Windows one-click `.exe` | Sometimes | **Yes** | N/A | No (source or Docker) |
| Embed in your pipeline | Hard | Hard | Hard | **Python SDK + CLI** |

### What VideoWipe is not

- Not a **soft subtitle** editor (`.srt` / `.ass`)
- Not a **translation** or re-caption product
- Not a promise of perfect pixels on every shot — fast motion and complex textures are harder; **preview first**
- Not a cloud SaaS — you run it yourself

## CLI usage

```bash
# Recommended: auto-detect and remove overlays
videowipe clean input.mp4 -o result/

# Only subtitles, only bottom of frame
videowipe clean input.mp4 --target subtitle --region bottom -o result/

# Natural-language intent
videowipe clean input.mp4 --intent "remove bottom Chinese subtitles" -o result/

# Preview detection only (no inpainting)
videowipe clean input.mp4 --preview -o plan/

# Execute a reviewed plan
videowipe clean input.mp4 --plan plan/wipe_plan.json -o result/

# Manual mask when you want full control
videowipe clean input.mp4 -m mask.png -o result/
```

#### `clean` options

| Flag | Description | Default |
|------|-------------|---------|
| `--target` | Target type (repeatable): `subtitle`, `timestamp`, `watermark`, `logo` | auto-detect all |
| `--region` | Screen region (repeatable): `top`, `bottom`, `top-left`, `top-right`, `bottom-left`, `bottom-right`, `center` | all regions |
| `--intent` | Natural-language cleanup intent | — |
| `--preview` | Write detection artifacts only (no inpainting) | off |
| `--plan` | Execute an existing `wipe_plan.json` (mutually exclusive with `-m, --mask`) | — |
| `--confirm` | Show detected targets and confirm before processing | off |
| `--detect-mode` | `fast` (24 frames); `balanced` (50) / `sensitive` (80) densely recheck detector-backed remove segments | `balanced` |
| `--ocr` | OCR: `auto`, `off`, `rapidocr` | `auto` |
| `--agent` | Local LLM CLI for intent-based selection (e.g. `claude`, `codex`) | — |
| `--external-command` | External inpainting command (bypasses built-in STTN) | — |
| `-g, --gap` | Frames per inpainting segment. `25` balances performance and quality; larger values add temporal context but grow compute and memory superlinearly | `25` |
| `-d, --dual` | Side-by-side original in the output | off |
| `-m, --mask` | Mask image path | auto |

#### Agent selection diagnostics

For `clean`, the CLI reports Agent status on stderr. SDK callers can read `WipeResult.agent_decision`, or `WipeEngine.agent_decision` after using the path-returning `process()` API. Planning also saves the record in `agent_decision.json` and `WipePlan.request["agent_decision"]`.

`status` is `not_requested`, `success`, `command_unavailable`, `timeout`, `execution_failed`, or `invalid_output`. Agent selection runs only with both an agent and an intent. A valid empty selection is successful and keeps every candidate; failures retain local-rule fallback. Duplicate IDs are deduplicated, while missing fields, invalid types, and unknown IDs are rejected.

`selection_source` identifies `agent`, `local_rules`, `user_selection`, `saved_plan`, or `manual_mask`. Replaying a plan reports no current Agent invocation; the plan retains its original planning record. Diagnostics contain fixed reason codes and do not store Agent commands, generated prompts, or subprocess output. Custom selection hooks returning candidate lists or `None` remain supported; an unclassified legacy failure uses `legacy_selector_failed`.

<details>
<summary><strong>Legacy: detext command</strong></summary>

`detext` auto-detects subtitles only. Prefer `clean` for new usage.

```bash
videowipe detext -v input.mp4 -o result/
videowipe detext -v input.mp4 -m mask.png -o result/
```

| Flag | Description | Default |
|------|-------------|---------|
| `-v, --video` | Input video path | required |
| `-m, --mask` | Mask image path | auto |
| `-o, --output` | Output directory | `result/` |
| `-w, --weight` | Model weight path (PyTorch `.pth`/`.pt`, or ONNX prefix) | auto |
| `-g, --gap` | Frames per inpainting segment; larger values cost more compute and memory | `25` |
| `-d, --dual` | Side-by-side original in the output | off |
| `--external-command` | External inpainting command | — |

</details>

## Docker

**CPU:**

```bash
docker pull ghcr.io/kkenny0/videowipe:latest
docker run --rm -v "$(pwd)":/data ghcr.io/kkenny0/videowipe clean /data/input.mp4 -o /data/result/
```

**GPU:**

```bash
docker pull ghcr.io/kkenny0/videowipe:gpu
docker run --rm --gpus all -v "$(pwd)":/data ghcr.io/kkenny0/videowipe:gpu clean /data/input.mp4 -o /data/result/
```

Or use the wrapper (auto-picks CPU/GPU):

```bash
./scripts/docker-videowipe.sh clean input.mp4 -o result/
```

| Image | Size | GPU | Notes |
|-------|------|-----|-------|
| `ghcr.io/kkenny0/videowipe:latest` | ~480 MB | No | CPU only, smallest |
| `ghcr.io/kkenny0/videowipe:gpu` | ~1.4 GB | Yes | Prebuilt GPU image |
| `videowipe:gpu` | ~1.4 GB | Yes | Local build tag |

Floating `latest` / `gpu` track the current main build. Pin versioned tags from GHCR after a successful release.

<details>
<summary><strong>Build from source</strong></summary>

```bash
docker build --target runtime-cpu -t videowipe:latest .
docker build --target runtime-gpu --build-arg VARIANT=gpu -t videowipe:gpu .
```

GPU image needs NVIDIA runtime for CUDA; otherwise ONNX Runtime falls back to CPU.

```bash
docker run --rm -v "$(pwd)":/data videowipe:latest clean /data/input.mp4 -o /data/result/
docker run --rm --gpus all -v "$(pwd)":/data videowipe:gpu clean /data/input.mp4 -o /data/result/
```

</details>

## Higher-quality inpainting (optional)

Default backend is **STTN** (works on CPU via ONNX). For tougher shots, plug in an external model.

[ProPainter](https://github.com/sczhou/ProPainter) is validated as a higher-quality option:

```bash
git clone https://github.com/sczhou/ProPainter.git ../models/ProPainter

videowipe clean input.mp4 --model propainter --propainter-dir ../models/ProPainter
# equivalent:
videowipe clean input.mp4 --external-command "python scripts/propainter_wipe.py"
```

> **Note:** ProPainter needs a GPU with ~16GB VRAM for 480p, and uses NTU S-Lab License 1.0 (non-commercial).

<details>
<summary><strong>Quality comparison: ProPainter vs STTN</strong></summary>

Multilingual music video (Korean + Burmese subtitles, 852×480, 10s). Same mask for both.

| Original | ProPainter (GPU fp16) | STTN (CPU ONNX) |
|----------|----------------------|-----------------|
| <img src="pics/comparison/others_original.png" width="260" alt="Original frame with hardcoded subtitles"> | <img src="pics/comparison/others_propainter.png" width="260" alt="ProPainter inpainting result"> | <img src="pics/comparison/others_sttn.png" width="260" alt="STTN inpainting result"> |

</details>

## Python API (for pipelines)

On supported Macs, Torch automatically uses MPS (CUDA → MPS → CPU). Explicit `device="cpu"` remains available through the Python API. Temporal plans skip crop bands with no active removal pixels in the emitted segment while retaining full context for active bands.

The same engine powers CLI, web, and Docker. Use it when you want batch jobs or a custom worker.

```python
from videowipe import remove_text

# Mask optional — regions auto-detected if omitted
remove_text(video="input.mp4", output="result/")
```

Full clean pipeline with target selection:

```python
from videowipe import WipeEngine

engine = WipeEngine(task="clean", detect_mode="balanced", ocr="auto")
engine.process(
    video="input.mp4",
    targets=["subtitle", "watermark"],
    regions=["bottom"],
    intent="remove Chinese subtitles and logo watermark",
    output="result/",
)
engine.cleanup()
```

Batch with a long-lived engine (model stays loaded):

```python
from videowipe import CancellationToken, WipeEngine, WipeRequest

with WipeEngine(task="detext") as engine:
    result = engine.run(
        WipeRequest(video="clip1.mp4", mask="mask.png", output_dir="result/clip1"),
        cancellation=CancellationToken(),
    )
    print(result.output_path, result.backend, result.timings)
```

See [examples/batch_worker.py](examples/batch_worker.py) and [examples/custom_inpainter.py](examples/custom_inpainter.py).

<details>
<summary><strong>Review and edit the WipePlan</strong></summary>

Generate a plan without loading the inpainting model, edit track `action` / `segments` in JSON (do not edit the sidecar `.npz` masks), then execute:

```python
from videowipe import CancellationToken, WipeEngine, WipeRequest

engine = WipeEngine(task="clean")
plan = engine.plan(
    WipeRequest(video="input.mp4", output_dir="plan/"),
    on_candidates=lambda snapshot: print(snapshot["default_selected_ids"]),
    cancellation=CancellationToken(),
)
engine.cleanup()

with WipeEngine(task="clean") as engine:
    result = engine.run(WipeRequest(
        video="input.mp4",
        output_dir="result/",
        plan="plan/wipe_plan.json",
    ))
```

Optional `on_candidates` receives an independent metadata snapshot after candidate evidence is saved, before temporal refinement. Use it to show an early review; wait for `plan()` to return before execution. Exceptions from the callback propagate.

```bash
videowipe clean input.mp4 --preview -o plan/
videowipe clean input.mp4 --plan plan/wipe_plan.json -o result/
```

The plan is ordinary JSON — no LLM or cloud required. A plan is bound to its source video.

</details>

## FAQ

**Does VideoWipe remove soft subtitles (`.srt` / `.ass`)?**  
No. Soft tracks are separate files or streams. VideoWipe removes **hardcoded / burn-in** text painted into the video frames.

**Do my videos leave my computer?**  
Default path is fully local (CLI, web UI on `127.0.0.1`, Docker with a bind mount). Nothing is uploaded to a VideoWipe cloud.

**Is the original audio kept?**  
Yes. Downloaded / output MP4 keeps the source audio track.

**Do I need a GPU?**  
No. CPU + ONNX Runtime works. GPU images and PyTorch/ProPainter paths are faster or higher quality when available.

**Is it on PyPI?**  
Not yet. Install from this repo or pull the Docker image.

**Hardcoded subtitle vs watermark — can I choose?**  
Yes. Use `--target subtitle` / `--target watermark` / `--region bottom`, natural-language `--intent`, or the web UI track toggles.

**STTN or ProPainter?**  
STTN is the default (lighter, CPU-friendly). ProPainter often looks better on hard regions but needs more VRAM and a non-commercial license for that model.

**Will cleanup always look perfect?**  
No tool can guarantee that. Fast motion, thin textures, and semi-transparent marks are harder. Use **preview / confirm** before a long run.

**Can I plug this into my own product or worker?**  
Yes. Treat VideoWipe as an embeddable engine: one `WipeEngine`, stable request/result types, optional custom inpainters. Product boundary is detect → plan → inpaint — not a full NLE or cloud studio.

**How is this different from video-subtitle-remover (VSR)?**  
VSR is a desktop GUI with a Windows package. VideoWipe is preview-first and built to run from CLI, Docker, a local web UI, or your own worker. Same job (hardcoded subtitle / watermark removal), different way to operate it.

## Support

If VideoWipe saves you time on subtitle, watermark, or overlay cleanup:

<https://kkenny0.github.io/support/>

Support helps maintain model packaging, Docker images, detection tuning, and docs.

## Related projects

| Project | Relationship |
|---------|--------------|
| [Video-Auto-Wipe](https://github.com/a312863063/Video-Auto-Wipe) | Ancestor this repo derives from |
| [video-subtitle-remover (VSR)](https://github.com/YaoFANGUK/video-subtitle-remover) | Popular desktop GUI for the same job |
| [STTN](https://github.com/researchmm/STTN) | Default inpainting model |
| [OnnxOCR](https://github.com/jingsongliujing/OnnxOCR) | Built-in text detection |
| [ProPainter](https://github.com/sczhou/ProPainter) | Optional higher-quality inpainter (not bundled) |
| [InpaintDelogo](https://github.com/Purfview/InpaintDelogo) | AviSynth+ delogo plugin, different stack |

## Credits

Built on [STTN](https://github.com/researchmm/STTN) and the original [Video-Auto-Wipe](https://github.com/a312863063/Video-Auto-Wipe). Built-in text detection from [OnnxOCR](https://github.com/jingsongliujing/OnnxOCR).

## License

GNU General Public License v3.0 — see [LICENSE](LICENSE).

This repository derives from GPL-3.0-licensed Video-Auto-Wipe. If you distribute VideoWipe or a combined work, review the GPL-3.0 obligations for your distribution model.

## Star History

<a href="https://www.star-history.com/?repos=KKenny0%2Fvideowipe&type=date&legend=top-left">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/chart?repos=KKenny0/videowipe&type=date&theme=dark&legend=top-left&sealed_token=Ocoofe793tAMlarurXhegI2A9NIEC5YIpP2Cz-YgNw1B89AGk08cXRlJw2HNRGjszo-EFjTFczzN4B7nCZmpl313BQKr4pMFCZTxOUMjKUEhUC9M78uQn2Uc04M2uH07nmaDAtJlldSHdnz4TXHJOW5ZjXWzGvZZUfdeCwp-3mrtL92xORJTNgaRZvFQ" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/chart?repos=KKenny0/videowipe&type=date&legend=top-left&sealed_token=Ocoofe793tAMlarurXhegI2A9NIEC5YIpP2Cz-YgNw1B89AGk08cXRlJw2HNRGjszo-EFjTFczzN4B7nCZmpl313BQKr4pMFCZTxOUMjKUEhUC9M78uQn2Uc04M2uH07nmaDAtJlldSHdnz4TXHJOW5ZjXWzGvZZUfdeCwp-3mrtL92xORJTNgaRZvFQ" />
   <img alt="Star History Chart" src="https://api.star-history.com/chart?repos=KKenny0/videowipe&type=date&legend=top-left&sealed_token=Ocoofe793tAMlarurXhegI2A9NIEC5YIpP2Cz-YgNw1B89AGk08cXRlJw2HNRGjszo-EFjTFczzN4B7nCZmpl313BQKr4pMFCZTxOUMjKUEhUC9M78uQn2Uc04M2uH07nmaDAtJlldSHdnz4TXHJOW5ZjXWzGvZZUfdeCwp-3mrtL92xORJTNgaRZvFQ" />
 </picture>
</a>
