"""Build the Desktop's self-contained, versioned engine payload (no user data).

Run before tauri build on CI/developer machines; first launch needs no Python.
uv archives come from a pinned official release and are checked before extraction.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import re
import tarfile
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
UV_VERSION = "0.13.10"
LINUX_UV_HEADER = b"QUV1"  # Keep AppImage's linuxdeploy from rewriting this ELF resource.
UV = {
    "windows": ("uv-x86_64-pc-windows-msvc.zip", "297b3881fe1adfb922becc2c1613202abb41dc83ea5ff43d472aa087ca1f8683", "uv.exe"),
    "linux": ("uv-x86_64-unknown-linux-gnu.tar.gz", "bf65ac1a0af10f92c522d91ac096c7c0a39657647b155577e7836c2cbbb4526c", "uv-linux"),
}


def source_files(root=ROOT):
    for top in ("src", "quintessentia_cli"):
        for path in sorted((root / top).rglob("*.py")):
            if "__pycache__" not in path.parts and not path.is_symlink():
                yield path.relative_to(root).as_posix(), path
    for name in ("quintessentia.py", "LICENSE", "NOTICE", "installer/runtime-requirements.txt"):
        yield name, root / name
    for path in sorted((root / "src/native").rglob("*")):
        if path.is_file() and not path.is_symlink() and path.suffix in (".cu", ".cuh", ".cpp", ".h"):
            yield path.relative_to(root).as_posix(), path
    for path in sorted((root / "installer/licenses").glob("*.txt")):
        yield path.relative_to(root).as_posix(), path


def write_engine_archive(archive: Path, root=ROOT):
    identity = hashlib.sha256()
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for name, path in sorted(source_files(root), key=lambda item: item[0]):
            # Git's Windows CRLF conversion must not create another Linux env.
            data = path.read_bytes().replace(b'\r\n', b'\n')
            identity.update(name.encode('utf-8') + b'\0' + len(data).to_bytes(8, 'little') + data)
            info = zipfile.ZipInfo(name, (2026, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, data)
    return identity.hexdigest()


def build(out: Path, cache: Path, target: str):
    out.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    archive = out / "engine.zip"
    source_hash = write_engine_archive(archive)
    manifest = {
        "version": re.search(r'__version__ = "([^"]+)"', (ROOT / "quintessentia_cli/__init__.py").read_text()).group(1),
        "engine_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
        "source_sha256": source_hash,
        "uv_version": UV_VERSION, "files": {}, "executables": {},
    }
    for platform in (["linux", "windows"] if target == "windows" else ["linux"]):
        filename, sha, executable = UV[platform]
        saved = cache / filename
        if not saved.is_file() or hashlib.sha256(saved.read_bytes()).hexdigest() != sha:
            url = f"https://github.com/astral-sh/uv/releases/download/{UV_VERSION}/{filename}"
            print(f"Downloading {url}", flush=True)
            with urllib.request.urlopen(url, timeout=90) as response:
                raw = response.read()
            if hashlib.sha256(raw).hexdigest() != sha:
                raise ValueError(f"SHA256 mismatch: {filename}")
            saved.write_bytes(raw)
        raw = saved.read_bytes()
        if filename.endswith(".zip"):
            with zipfile.ZipFile(io.BytesIO(raw)) as z:
                data = z.read("uv.exe")
        else:
            with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tar:
                members = [m for m in tar if m.name.endswith("/uv") and m.isfile()]
                if len(members) != 1:
                    raise ValueError("uv archive layout changed")
                data = tar.extractfile(members[0]).read()
        path = out / executable
        manifest["executables"][executable] = hashlib.sha256(data).hexdigest()
        if platform == "linux":
            data = LINUX_UV_HEADER + data
        path.write_bytes(data)
        path.chmod(0o644 if platform == "linux" else 0o755)
        manifest["files"][executable] = hashlib.sha256(data).hexdigest()
    data = (ROOT / "installer/bootstrap.py").read_bytes()
    (out / "bootstrap.py").write_bytes(data)
    manifest["files"]["bootstrap.py"] = hashlib.sha256(data).hexdigest()
    for path in (ROOT / "installer/licenses").glob("*.txt"):
        (out / path.name).write_bytes(path.read_bytes())
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--target", choices=("windows", "linux"), required=True)
    p.add_argument("--output", type=Path, default=ROOT / "desktop/src-tauri/bootstrap")
    p.add_argument("--cache", type=Path, default=Path.home() / ".cache/quintessentia-build")
    args = p.parse_args()
    build(args.output, args.cache, args.target)
