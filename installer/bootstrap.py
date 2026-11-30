"""Stdlib-only installer executed by bundled uv and a managed CPython.

Never modifies an existing source checkout, models, OS Python or NVIDIA driver.
Every version/backend has its own environment; the UI switches only after probes pass.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import signal
import subprocess
import sys
import time
import zipfile


class Cancelled(RuntimeError):
    pass


@contextmanager
def installation_lock(prefix: Path):
    """Windows Desktop/WSL and Linux Desktop may share one managed prefix."""
    prefix.mkdir(parents=True, exist_ok=True)
    with (prefix / 'setup.lock').open('a+b') as lock:
        lock.seek(0, 2)
        if lock.tell() == 0:
            lock.write(b'0'); lock.flush()
        lock.seek(0)
        try:
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError('Another installation is using this engine library; wait for it, then retry.') from exc
        try:
            yield
        finally:
            lock.seek(0)
            if os.name == 'nt':
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(lock, fcntl.LOCK_UN)


def safe_extract(archive: Path, root: Path):
    """Only files from the build whitelist; reject traversal/symlinks before writing."""
    with zipfile.ZipFile(archive) as z:
        for info in z.infolist():
            name = PurePosixPath(info.filename)
            if (name.is_absolute() or ".." in name.parts or "\\" in info.filename
                    or ":" in info.filename or (info.external_attr >> 16) & 0o170000 == 0o120000):
                raise ValueError(f"Unsafe engine archive member: {info.filename}")
        z.extractall(root)


def archive_source_sha256(archive: Path):
    identity = hashlib.sha256()
    with zipfile.ZipFile(archive) as z:
        for info in sorted(z.infolist(), key=lambda item: item.filename):
            if info.is_dir():continue
            data = z.read(info).replace(b'\r\n', b'\n')
            identity.update(info.filename.encode('utf-8') + b'\0' + len(data).to_bytes(8, 'little') + data)
    return identity.hexdigest()


def run(argv, cancel: Path, *, env=None, cwd=None):
    print("[setup] " + " ".join(map(str, argv)), flush=True)
    creation = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {"start_new_session": True}
    child = subprocess.Popen(list(map(str, argv)), cwd=cwd, env=env, **creation)
    try:
        while child.poll() is None:
            if cancel.exists():
                raise Cancelled("Installation cancelled; retry reuses completed downloads.")
            time.sleep(.25)
        if child.returncode:
            raise RuntimeError(f"Command failed (exit {child.returncode}): {argv[0]}")
    finally:
        if child.poll() is None:
            if os.name == "nt":
                subprocess.run(["taskkill", "/PID", str(child.pid), "/T", "/F"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=subprocess.CREATE_NO_WINDOW)
            else:
                os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                if os.name != "nt":
                    os.killpg(child.pid, signal.SIGKILL)
                else:
                    child.kill()
                child.wait()


def install(args):
    with installation_lock(args.prefix.expanduser().resolve()):
        return _install_locked(args)


def _install_locked(args):
    bundle = args.bundle.resolve()
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    archive = bundle / "engine.zip"
    sha = hashlib.sha256(archive.read_bytes()).hexdigest()
    if sha != manifest["engine_sha256"]:
        raise ValueError("Bundled engine checksum mismatch")
    source_sha = manifest.get('source_sha256', sha)
    if 'source_sha256' in manifest and archive_source_sha256(archive) != source_sha:
        raise ValueError('Bundled source identity mismatch')
    if args.cancel.exists():
        raise Cancelled("Installation cancelled")
    # Do not place managed environments inside a user source/model directory.
    prefix = args.prefix.expanduser().resolve()
    identity = f'{manifest["version"]}-{source_sha[:12]}-{args.backend}'
    root = prefix / "envs" / identity
    root.mkdir(parents=True, exist_ok=True)
    safe_extract(archive, root)
    if args.models and not args.models.expanduser().is_absolute():
        raise ValueError("Choose an absolute model library path")
    models = (args.models or prefix / "models").expanduser().resolve()
    if models.is_relative_to(root):
        raise ValueError("Choose a model folder outside the versioned engine environment")
    models.mkdir(parents=True, exist_ok=True)
    (root / "quintessentia.install.json").write_text(json.dumps({"models_dir": str(models)}), encoding="utf-8")
    uv = Path(os.environ["UV_BOOTSTRAP_EXECUTABLE"])
    env = os.environ.copy()
    env.update(UV_NO_CONFIG="1", UV_NO_PROGRESS="1", PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")
    venv = root / ".venv"
    py = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not py.is_file():
        run([uv, "venv", "--python", sys.executable, venv], args.cancel, env=env)
    index = "https://download.pytorch.org/whl/" + ("cu126" if args.backend == "cuda" else "cpu")
    run([uv, "pip", "install", "--python", py, "--index-url", index, "torch==2.14.1"], args.cancel, env=env)
    run([uv, "pip", "install", "--python", py, "--index-url", "https://pypi.org/simple", "-r", root / "installer/runtime-requirements.txt"], args.cancel, env=env)
    env["QUINTESSENTIA_ROOT"] = str(root)
    # Both the actual CLI and the CUDA device must work before returning success.
    run([py, root / "quintessentia.py", "--version"], args.cancel, env=env, cwd=root)
    run([py, root / "quintessentia.py", "models", "--json"], args.cancel, env=env, cwd=root)
    probe = root / "setup_probe.json"
    check = (
        "import json,torch,transformers;from pathlib import Path;"
        "cuda=torch.cuda.is_available();"
        + ("assert cuda, 'CUDA unavailable: driver/device check failed; select CPU or fix the driver';"
           "assert torch.ones(16,device='cuda').sum().item()==16;torch.cuda.synchronize();"
           f"import sys;sys.path.insert(0,{str(root)!r});"
           "from src.quintessentia_nvrtc import reduce_routed_parts;"
           "assert (reduce_routed_parts(torch.ones((2,32),device='cuda',dtype=torch.float32))==2).all().item();"
           "torch.cuda.synchronize();"
           if args.backend == "cuda" else "")
        + f"Path({str(probe)!r}).write_text(json.dumps(dict(torch=torch.__version__,transformers=transformers.__version__,cuda=cuda)))"
    )
    run([py, "-c", check], args.cancel, env=env, cwd=root)
    if args.cancel.exists():
        raise Cancelled("Installation cancelled")
    report = dict(root=str(root), python=str(py), modelsDir=str(models), backend=args.backend,
                  version=manifest["version"], engineSha256=sha, sourceSha256=source_sha, **json.loads(probe.read_text()))
    args.result.parent.mkdir(parents=True, exist_ok=True)
    temp = args.result.with_suffix(".tmp")
    temp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(args.result)
    print("[setup] Ready. Select or download a model to run the generation check.", flush=True)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--prefix", type=Path, required=True)
    p.add_argument("--models", type=Path)
    p.add_argument("--backend", choices=("cpu", "cuda"), required=True)
    p.add_argument("--cancel", type=Path, required=True)
    p.add_argument("--result", type=Path, required=True)
    try:
        install(p.parse_args())
    except (Cancelled, RuntimeError, ValueError) as exc:
        print(f"[setup] {exc}", file=sys.stderr, flush=True)
        sys.exit(1)
