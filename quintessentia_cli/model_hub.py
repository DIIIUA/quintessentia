"""Managed downloads keep their original files and a small local source receipt."""
import hashlib
import json
from pathlib import Path

from .model_reference import parse_hf_reference
from .model_source import hf_repo_files, hf_snapshot, ModelNotFoundError, select_hf_files
from .runtime_config import model_storage_dir


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def register_model(root, folder):
    registry = Path(root)/"data"/"model-paths.json"
    paths = json.loads(registry.read_text("utf-8")) if registry.is_file() else []
    if not isinstance(paths, list) or not all(isinstance(p,str) for p in paths):
        raise ModelNotFoundError("Invalid local model-path registry")
    paths = sorted(set(paths+[str(Path(folder).resolve())]))
    save_json(registry, paths)


def download_model(reference, root, *, directory=None, filename=None, revision=None):
    ref = parse_hf_reference(reference, filename=filename, revision=revision)
    name = ref.repo_id.replace("/", "__")[:80]
    if ref.filename:
        name += "--"+hashlib.sha256(ref.filename.encode()).hexdigest()[:8]
    requested_revision = ref.revision or "main"
    if requested_revision != "main":
        name += "--"+hashlib.sha256(requested_revision.encode()).hexdigest()[:8]
    target = Path(directory).expanduser().resolve() if directory else model_storage_dir(root)/name
    marker = target/"quintessentia-source.json"
    identity = dict(repo_id=ref.repo_id, filename=ref.filename)
    if marker.is_file():
        old = json.loads(marker.read_text("utf-8"))
        if any(old.get(k) != v for k,v in identity.items()):
            raise ModelNotFoundError("The destination belongs to a different model/quantization; choose another directory")
        if (old.get("requested_revision") or "main") != requested_revision:
            raise ModelNotFoundError("The destination belongs to another revision; choose a new directory")
    elif target.exists() and any(target.iterdir()):
        raise ModelNotFoundError("The download destination is not empty. Choose an empty directory or load its existing model with --model")
    else:
        # A new download first asks the Hub what it would fetch, so an inaccessible
        # repository or an unchosen GGUF variant leaves no empty model folder behind.
        select_hf_files(ref.repo_id, hf_repo_files(ref.repo_id, ref.revision), ref.filename)
    target.mkdir(parents=True, exist_ok=True)
    receipt = dict(**identity, requested_revision=requested_revision, status="downloading", runtime_subdir=".",
                   adaptation="on_demand", preparation=None)
    save_json(marker, receipt)
    try:
        model = hf_snapshot(ref.repo_id, True, local_dir=target, filename=ref.filename, revision=ref.revision)
        receipt.update(status="downloaded", runtime_subdir=model.resolve().relative_to(target.resolve()).as_posix())
        save_json(marker, receipt)
        register_model(root, target)
        return model.resolve(), marker, receipt
    except Exception as exc:
        receipt.update(status="download_failed", error_type=type(exc).__name__)
        save_json(marker, receipt)
        # Network failures should be concise at the CLI; keep completed files
        # for the Hub's normal resumable download path.
        if isinstance(exc, (OSError, ValueError)):
            raise
        raise ModelNotFoundError(f"Hugging Face download failed ({type(exc).__name__}); completed files were retained for retry") from exc


def _import_files(source):
    """Model files to copy: everything except the Hub's download cache and unfinished parts."""
    for path in sorted(source.rglob("*")):
        relative = path.relative_to(source)
        if ".cache" in relative.parts or path.name.endswith(".incomplete") or not path.is_file():
            continue
        yield path, relative


def import_model(source, root, *, name=None):
    """Copies a model folder from another engine's library (for example WSL ↔ Windows) into this one.

    Each engine keeps its own library, so a model downloaded by one engine is invisible to the other.
    The copy goes to a hidden temporary folder first; only a complete copy gets the model's name.
    """
    import shutil
    from .model_source import DownloadProgress, detect_format, runtime_model_dir
    source = Path(source).expanduser()
    if not source.is_dir():
        raise ModelNotFoundError(f"Model folder not found: {source}")
    if detect_format(runtime_model_dir(source)) is None:
        raise ModelNotFoundError(f"{source} holds no GGUF, safetensors or Quintessentia weights")
    name = name or source.name
    if not name or name.startswith(".") or any(c in name for c in "/\\:"):
        raise ModelNotFoundError(f"Invalid model folder name: {name!r}")
    library = model_storage_dir(root)
    target = library/name
    if target.exists():
        raise ModelNotFoundError(f"{name} is already in this engine's library: {target}")
    files = list(_import_files(source))
    total = sum(path.stat().st_size for path, _ in files)
    staging = library/f".importing-{name}"
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    print(f"[Quintessentia] Copying {source} -> {target}", flush=True)
    try:
        with DownloadProgress(staging, total or None, verb="copy"):
            for path, relative in files:
                destination = staging/relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, destination)
                if destination.stat().st_size != path.stat().st_size:
                    raise ModelNotFoundError(f"Copy of {relative} is incomplete")
        staging.replace(target)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return target
