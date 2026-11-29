from pathlib import Path

import pytest

from videowipe import weights
from videowipe.backends import _detect_backend
from videowipe.engine import WipeEngine


def test_backend_extension_detection_is_explicit():
    assert _detect_backend("model.onnx") == "onnx"
    assert _detect_backend("model.pth") == "torch"
    assert _detect_backend("model.pt") == "torch"
    with pytest.raises(ValueError, match="Unsupported weight file"):
        _detect_backend("model.bin")


@pytest.mark.parametrize(
    ("weight", "available"),
    [
        ("explicit.onnx", {"onnxruntime"}),
        ("explicit.pth", {"torch", "torchvision"}),
    ],
)
def test_explicit_weight_bypasses_default_backend_selection(
    monkeypatch, weight, available,
):
    import videowipe.engine as engine_module

    loaded = []

    class FakeInpainter:
        backend = object()

        def load(self, weight_path, device="auto"):
            loaded.append(weight_path)

    monkeypatch.setattr(
        engine_module, "_module_available", lambda name: name in available,
    )
    monkeypatch.setattr(
        engine_module,
        "ensure_weight",
        lambda *args: pytest.fail("explicit weight must not resolve a default"),
    )
    monkeypatch.setattr(
        engine_module,
        "ensure_onnx_weights",
        lambda *args: pytest.fail("explicit weight must not resolve a default"),
    )
    monkeypatch.setattr(
        engine_module.get_registry(), "create", lambda name: FakeInpainter(),
    )

    WipeEngine(weight=weight)._ensure_model()

    assert loaded == [weight]


def test_ensure_weight_downloads_once_and_reuses_local_file(tmp_path, monkeypatch):
    monkeypatch.setenv("VIDEOWIPE_WEIGHTS_DIR", str(tmp_path))
    weight_file = tmp_path / "sttn.pth"
    downloads = []

    def retrieve(url, temporary, reporthook):
        downloads.append(url)
        assert not weight_file.exists()
        Path(temporary).write_bytes(b"model weights")

    monkeypatch.setattr(weights.urllib.request, "urlretrieve", retrieve)

    assert weights.ensure_weight(weight_file.name, version="v0.2.0") == str(weight_file)
    assert weights.ensure_weight(weight_file.name, version="v0.2.0") == str(weight_file)
    assert len(downloads) == 1
    assert downloads[0].endswith("/v0.2.0/sttn.pth")
    assert weight_file.read_bytes() == b"model weights"
    assert list(tmp_path.iterdir()) == [weight_file]
