import hashlib
import json
import os
import shlex
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from videowipe import _config, _infra, propainter_wipe, weights
from videowipe._infra import atomic_write_json, feather_mask, safe_child_path, sha256_file, split_command

ONNX_FILES = tuple(
    f"sttn_{stage}.onnx{suffix}"
    for stage in ("encoder", "transformer", "decoder")
    for suffix in ("", ".data")
)


def test_weights_dir_is_read_at_call_time(monkeypatch, tmp_path):
    for directory in (tmp_path / "first", tmp_path / "second"):
        monkeypatch.setenv("VIDEOWIPE_WEIGHTS_DIR", str(directory))
        assert _config.get_weights_dir() == str(directory)
        assert not directory.exists()
        assert weights.get_weights_dir() == str(directory)
        assert directory.is_dir()
    monkeypatch.setenv("VIDEOWIPE_WEIGHTS_DIR", "")
    assert _config.get_weights_dir() == os.path.expanduser("~/.videowipe/weights")


def test_jobs_dir_is_read_at_call_time(monkeypatch, tmp_path):
    monkeypatch.setenv("VIDEOWIPE_JOBS_DIR", str(tmp_path))
    assert _config.get_jobs_dir() == str(tmp_path)
    monkeypatch.setenv("VIDEOWIPE_JOBS_DIR", "")
    assert _config.get_jobs_dir() == "jobs"


def test_propainter_dir_precedence(monkeypatch, tmp_path):
    monkeypatch.delenv("VIDEOWIPE_PROPAINTER_DIR", raising=False)
    monkeypatch.delenv("VIDEOWIPE_PROPINTER_DIR", raising=False)
    assert _config.get_propainter_dir() is None
    monkeypatch.setenv("VIDEOWIPE_PROPINTER_DIR", "legacy")
    assert propainter_wipe._resolve_propainter_dir() == "legacy"
    monkeypatch.setenv("VIDEOWIPE_PROPAINTER_DIR", "primary")
    assert propainter_wipe._resolve_propainter_dir() == "primary"
    assert propainter_wipe._resolve_propainter_dir(tmp_path) == str(tmp_path)
    monkeypatch.setenv("VIDEOWIPE_PROPAINTER_DIR", "")
    assert propainter_wipe._resolve_propainter_dir() == "legacy"


@pytest.mark.parametrize("missing", ONNX_FILES)
def test_ensure_onnx_weights_downloads_only_the_missing_shard(monkeypatch, tmp_path, missing):
    monkeypatch.setenv("VIDEOWIPE_WEIGHTS_DIR", str(tmp_path))
    for name in ONNX_FILES:
        if name != missing:
            (tmp_path / name).write_bytes(b"cached")
    downloaded = []

    def retrieve(url, temporary, reporthook):
        downloaded.append(url.rsplit("/", 1)[-1])
        Path(temporary).write_bytes(b"downloaded")

    monkeypatch.setattr(weights.urllib.request, "urlretrieve", retrieve)
    assert weights.ensure_onnx_weights() == str(tmp_path / "sttn")
    assert weights.ensure_onnx_weights() == str(tmp_path / "sttn")
    assert downloaded == [missing]
    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == {
        name: b"downloaded" if name == missing else b"cached" for name in ONNX_FILES
    }


def test_failed_download_cleans_partial_file_and_keeps_completed_shards(monkeypatch, tmp_path):
    monkeypatch.setenv("VIDEOWIPE_WEIGHTS_DIR", str(tmp_path))
    cached, completed, failed, *_ = ONNX_FILES
    (tmp_path / cached).write_bytes(b"cached")
    attempted = []

    def retrieve(url, temporary, reporthook):
        name = url.rsplit("/", 1)[-1]
        attempted.append(name)
        Path(temporary).write_bytes(b"payload")
        if name == failed and attempted.count(name) == 1:
            raise OSError("connection dropped")

    monkeypatch.setattr(weights.urllib.request, "urlretrieve", retrieve)
    with pytest.raises(RuntimeError, match="connection dropped"):
        weights.ensure_onnx_weights()
    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == {
        cached: b"cached",
        completed: b"payload",
    }
    assert weights.ensure_onnx_weights() == str(tmp_path / "sttn")
    assert attempted == [completed, failed, *ONNX_FILES[2:]]
    assert sorted(path.name for path in tmp_path.iterdir()) == sorted(ONNX_FILES)


@pytest.mark.parametrize("child", ["", ".", "..", "dir/../child", "/child", r"..\child", r"C:\child"])
def test_safe_child_path_rejects_unsafe_names(tmp_path, child):
    with pytest.raises(ValueError, match="unsafe child path"):
        safe_child_path(tmp_path, child)


def test_safe_child_path_supports_nested_or_bare_names(tmp_path):
    assert safe_child_path(tmp_path, "parent/child") == tmp_path.resolve() / "parent" / "child"
    assert safe_child_path(tmp_path, "child", bare_name_only=True) == tmp_path.resolve() / "child"
    for child in ("parent/child", r"parent\child"):
        with pytest.raises(RuntimeError, match="expected a basename"):
            safe_child_path(tmp_path, child, bare_name_only=True, error_cls=RuntimeError, message="expected a basename")


def test_safe_child_path_rejects_escapes_and_optional_symlink_hops(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    (root / "inside").mkdir()
    (root / "internal").symlink_to(root / "inside", target_is_directory=True)
    (root / "external").symlink_to(tmp_path, target_is_directory=True)

    assert safe_child_path(root, "internal/file") == root.resolve() / "inside" / "file"
    with pytest.raises(ValueError):
        safe_child_path(root, "internal/file", reject_symlinks=True)
    with pytest.raises(ValueError):
        safe_child_path(root, "external/file")


def test_atomic_write_json_replaces_complete_file_and_cleans_failed_write(monkeypatch, tmp_path):
    destination = tmp_path / "document.json"
    destination.write_bytes(b'{"original": true}')
    replace = os.replace
    expected = '{\n  "a": "字",\n  "b": 2\n}\n'.encode()

    def checked_replace(temporary, path):
        assert path == destination
        assert temporary.parent == destination.parent
        assert temporary.read_bytes() == expected
        assert destination.read_bytes() == b'{"original": true}'
        replace(temporary, path)

    monkeypatch.setattr(_infra.os, "replace", checked_replace)
    atomic_write_json(destination, {"b": 2, "a": "字"}, indent=2, sort_keys=True, trailing_newline=True)
    assert destination.read_bytes() == expected
    assert json.loads(expected) == {"a": "字", "b": 2}

    def fail_replace(temporary, path):
        raise OSError("replace failed")

    monkeypatch.setattr(_infra.os, "replace", fail_replace)
    with pytest.raises(OSError, match="replace failed"):
        atomic_write_json(destination, {"new": True})
    with pytest.raises(ValueError, match="Out of range"):
        atomic_write_json(destination, {"invalid": float("nan")})
    assert destination.read_bytes() == expected
    assert list(tmp_path.iterdir()) == [destination]


def test_atomic_write_json_refuses_symlink_destination(tmp_path):
    target = tmp_path / "target.json"
    target.write_bytes(b"unchanged")
    link = tmp_path / "link.json"
    link.symlink_to(target)
    with pytest.raises(ValueError, match="symlink"):
        atomic_write_json(link, {"new": True})
    assert target.read_bytes() == b"unchanged"
    assert link.is_symlink()


@pytest.mark.parametrize("single_channel", [False, True])
def test_feather_mask_preserves_shape_and_opaque_core(single_channel):
    mask = np.zeros((13, 13), dtype=np.uint8)
    mask[5:8, 5:8] = 1
    if single_channel:
        mask = mask[..., None]

    binary = feather_mask(mask, 0)
    assert binary.dtype == np.uint8
    np.testing.assert_array_equal(binary, mask)

    feathered = feather_mask(mask, 2)
    assert feathered.shape == mask.shape
    assert feathered.dtype == np.float32
    assert np.all(feathered[mask == 1] == 1)
    assert 0 < feathered[6, 4].item() < 1
    assert feathered[0, 0].item() == 0
    assert np.all((feathered >= 0) & (feathered <= 1))


def test_sha256_file_reads_in_chunks(tmp_path):
    path = tmp_path / "file"
    payload = b"multiple chunks"
    path.write_bytes(payload)
    assert sha256_file(path, chunk_size=3) == hashlib.sha256(payload).hexdigest()


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        (r'"C:\Program Files\python.exe" "a b.py" &', [r"C:\Program Files\python.exe", "a b.py", "&"]),
        (r"C:\Python\python.exe C:\scripts\a#b.py", [r"C:\Python\python.exe", r"C:\scripts\a#b.py"]),
        (r'''"C:\Users\O'Brien\python.exe"''', [r"C:\Users\O'Brien\python.exe"]),
    ],
)
def test_split_command_preserves_windows_paths(monkeypatch, command, expected):
    monkeypatch.setattr(_infra, "os", SimpleNamespace(name="nt"))
    assert split_command(command) == expected


def test_split_command_accepts_shlex_quoted_windows_command(monkeypatch):
    monkeypatch.setattr(_infra, "os", SimpleNamespace(name="nt"))
    executable = r"C:\Program Files\python.exe"
    code = "print('hello')"
    command = f"{shlex.quote(executable)} -c {shlex.quote(code)}"
    assert split_command(command) == [executable, "-c", code]


@pytest.mark.parametrize("quote", ['"', "'"])
def test_split_command_rejects_unclosed_windows_quotes(monkeypatch, quote):
    monkeypatch.setattr(_infra, "os", SimpleNamespace(name="nt"))
    with pytest.raises(ValueError, match="No closing quotation"):
        split_command(f"python {quote}a b.py")
