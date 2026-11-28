"""Auto-download model weights from GitHub Releases."""
from __future__ import annotations

import logging
import os
import urllib.request

from tqdm import tqdm

from videowipe import _config
from videowipe._infra import atomic_binary_writer

logger = logging.getLogger(__name__)

_RELEASE_BASE = (
    "https://github.com/KKenny0/videowipe/releases/download"
)

_MANUAL_DOWNLOAD_MSG = (
    "Automatic download failed. Download the weight file manually from:\n"
    "  https://github.com/KKenny0/videowipe/releases\n"
    "Place it in ~/.videowipe/weights/ or set VIDEOWIPE_WEIGHTS_DIR."
)


def get_weights_dir() -> str:
    weights_dir = _config.get_weights_dir()
    os.makedirs(weights_dir, exist_ok=True)
    return weights_dir


def ensure_weight(filename: str, version: str = "v0.1.0") -> str:
    """Return the local path to a weight file, downloading if necessary.

    Returns the absolute path to the weight file on disk.
    """
    weights_dir = get_weights_dir()
    local_path = os.path.join(weights_dir, filename)
    if os.path.isfile(local_path):
        return local_path

    url = f"{_RELEASE_BASE}/{version}/{filename}"
    logger.info("Downloading %s from %s", filename, url)

    try:
        _download_with_progress(url, local_path)
    except Exception as e:
        raise RuntimeError(
            f"Failed to download {filename}: {e}\n{_MANUAL_DOWNLOAD_MSG}"
        ) from e

    return local_path


def ensure_onnx_weights(base_name: str = "sttn", version: str = "v0.1.0") -> str:
    """Download all ONNX model files for a given base name.

    Downloads <base_name>_encoder.onnx[.data],
              <base_name>_transformer.onnx[.data],
              <base_name>_decoder.onnx[.data].

    Returns the base path (without .onnx) for use with ONNXBackend.
    """
    weights_dir = get_weights_dir()
    base_path = os.path.join(weights_dir, base_name)

    suffixes = [
        "_encoder.onnx", "_encoder.onnx.data",
        "_transformer.onnx", "_transformer.onnx.data",
        "_decoder.onnx", "_decoder.onnx.data",
    ]
    for suffix in suffixes:
        filename = f"{base_name}{suffix}"
        local_path = os.path.join(weights_dir, filename)
        if os.path.isfile(local_path):
            continue

        url = f"{_RELEASE_BASE}/{version}/{filename}"
        logger.info("Downloading %s from %s", filename, url)
        try:
            _download_with_progress(url, local_path)
        except Exception as e:
            raise RuntimeError(
                f"Failed to download {filename}: {e}\n{_MANUAL_DOWNLOAD_MSG}"
            ) from e

    return base_path


def _download_with_progress(url: str, dest: str) -> None:
    class _Progress(tqdm):
        def update_to(self, b: int = 1, bsize: int = 1, tsize: int | None = None):
            if tsize is not None:
                self.total = tsize
            self.update(b * bsize - self.n)

    with atomic_binary_writer(dest) as stream, _Progress(
        unit="B", unit_scale=True, desc=os.path.basename(dest), disable=not logger.isEnabledFor(logging.INFO)
    ) as pbar:
        urllib.request.urlretrieve(url, stream.name, reporthook=pbar.update_to)
