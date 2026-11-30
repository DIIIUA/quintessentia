"""First-run safety and shared-library contracts. No network, CUDA or model files."""
import hashlib
import json
import os
from pathlib import Path
import sys
import threading
import time
import zipfile

import pytest

from installer.bootstrap import Cancelled, run, safe_extract
from installer.build_payload import source_files
from quintessentia_cli.runtime_config import model_storage_dir


def test_linux_uv_resource_cannot_be_mistaken_for_an_elf_to_patch(tmp_path, monkeypatch):
    import io
    import tarfile
    from installer import build_payload
    original = b"\x7fELF-original-uv"
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode="w:gz") as tar:
        entry = tarfile.TarInfo("uv-test/uv")
        entry.size = len(original)
        tar.addfile(entry, io.BytesIO(original))
    cache = tmp_path / "cache"
    cache.mkdir()
    raw = archive.getvalue()
    (cache / "uv-test.tar.gz").write_bytes(raw)
    monkeypatch.setitem(build_payload.UV, "linux", ("uv-test.tar.gz", hashlib.sha256(raw).hexdigest(), "uv-linux"))
    out = tmp_path / "bundle"
    build_payload.build(out, cache, "linux")
    stored = (out / "uv-linux").read_bytes()
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert not stored.startswith(b"\x7fELF") and stored[4:] == original
    assert manifest["files"]["uv-linux"] == hashlib.sha256(stored).hexdigest()
    assert manifest["executables"]["uv-linux"] == hashlib.sha256(original).hexdigest()


def test_source_identity_and_archive_survive_windows_line_endings(tmp_path):
    from installer.build_payload import write_engine_archive
    from installer.bootstrap import archive_source_sha256
    root = tmp_path / 'source'
    for name in ['quintessentia.py', 'LICENSE', 'NOTICE', 'installer/runtime-requirements.txt', 'src/a.py']:
        p = root / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b'first\r\nsecond\r\n')
    a, b = tmp_path / 'windows.zip', tmp_path / 'linux.zip'
    first = write_engine_archive(a, root)
    for p in root.rglob('*'):
        if p.is_file():p.write_bytes(p.read_bytes().replace(b'\r\n', b'\n'))
    second = write_engine_archive(b, root)
    assert first == second and a.read_bytes() == b.read_bytes()
    assert archive_source_sha256(a) == first
    with zipfile.ZipFile(a) as z:
        assert all(m.create_system == 3 and m.external_attr >> 16 == 0o100644 for m in z.infolist())


def test_shared_managed_prefix_allows_only_one_installer_and_unlocks_after_failure(tmp_path):
    from installer.bootstrap import installation_lock
    with pytest.raises(ValueError, match='interrupted'):
        with installation_lock(tmp_path):
            with pytest.raises(RuntimeError, match='Another installation'):
                with installation_lock(tmp_path):
                    pytest.fail('Second installer acquired a live prefix')
            raise ValueError('interrupted')
    with installation_lock(tmp_path):
        pass


def test_payload_includes_actual_cuda_source_and_excludes_user_data():
    names = {name for name, _ in source_files()}
    assert "src/native/quintessentia_fused_quant.cu" in names
    assert "quintessentia.py" in names
    assert "quintessentia_cli/runtime_config.py" in names
    assert "installer/runtime-requirements.txt" in names
    assert not any(name.startswith(("models/", "data/", ".git/", "desktop/")) for name in names)
    assert not any(Path(name).suffix in (".bin", ".safetensors", ".log") for name in names)


@pytest.mark.parametrize("member", ["../escape", "/absolute", "C:/escape", "..\\escape"])
def test_payload_traversal_is_rejected_before_any_file_is_written(tmp_path, member):
    archive = tmp_path / "engine.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("safe.py", "ok")
        z.writestr(member, "bad")
    target = tmp_path / "target"
    with pytest.raises(ValueError, match="Unsafe"):
        safe_extract(archive, target)
    assert not target.exists()


def test_external_model_library_is_preserved_across_versioned_roots(tmp_path, monkeypatch):
    monkeypatch.delenv("QUINTESSENTIA_MODELS_DIR", raising=False)
    library = tmp_path / "models with spaces"
    for version in ("a", "b"):
        root = tmp_path / version
        root.mkdir()
        (root / "quintessentia.install.json").write_text(json.dumps({"models_dir": str(library)}))
        assert model_storage_dir(root) == library
    monkeypatch.setenv("QUINTESSENTIA_MODELS_DIR", str(tmp_path / "override"))
    assert model_storage_dir(root) == tmp_path / "override"
    monkeypatch.setenv("QUINTESSENTIA_MODELS_DIR", "relative/path")
    with pytest.raises(ValueError, match="absolute"):
        model_storage_dir(root)


def test_cancelling_setup_stops_its_own_child_and_allows_retry(tmp_path):
    cancel = tmp_path / "cancel"
    entered = tmp_path / "entered"
    completed = tmp_path / "completed"
    script = f"from pathlib import Path;import time;Path({str(entered)!r}).touch();time.sleep(30);Path({str(completed)!r}).touch()"
    def request_cancel():
        for _ in range(200):
            if entered.exists():
                cancel.touch()
                return
            time.sleep(.02)
    watcher = threading.Thread(target=request_cancel)
    watcher.start()
    started = time.monotonic()
    try:
        with pytest.raises(Cancelled):
            run([sys.executable, "-c", script], cancel)
    finally:
        watcher.join(timeout=5)
    assert entered.is_file() and not completed.exists()
    assert time.monotonic() - started < 15
    cancel.unlink()
    run([sys.executable, "-c", f"from pathlib import Path;Path({str(completed)!r}).touch()"], cancel)
    assert completed.exists()


def test_verification_report_contains_actual_architecture_and_separate_quality_scope(tmp_path):
    from test_cpu_independence import tiny_checkpoint
    from quintessentia_cli.cli import _verify_preparation
    from quintessentia_cli.runtime_config import PROJECT_ROOT
    tiny_checkpoint(tmp_path)
    report = _verify_preparation(tmp_path, root=PROJECT_ROOT, device="cpu", generation_tokens=3)
    assert report["architecture"] == "llama"
    assert report["finite_first_forward"]
    assert report["generation"]["generated_tokens"] > 0
    assert report["generation"]["answer_preview"]
    assert report["status"] == "generated"
    assert report["quality_against_source"] == "not_measured"
    assert report["larger_checkpoints_verified"] is False


@pytest.mark.parametrize("value", ["-1", "257"])
def test_invalid_generation_limit_is_rejected_as_usage_before_loading_model(value):
    from quintessentia_cli.cli import build_parser
    with pytest.raises(SystemExit) as exc:
        build_parser().parse_args(["prepare", "--generation-tokens", value])
    assert exc.value.code == 2
