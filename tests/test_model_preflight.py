"""An invalid model must not reserve RAM or start the engine constructor."""
import pytest
from quintessentia_cli import model_source
from quintessentia_cli.unified_runtime import _validate_model_before_pool


@pytest.mark.parametrize("ratio", [-0.1, 1.5, float("nan"), float("inf")])
def test_invalid_slice_ratio_is_rejected_even_without_any_local_model(monkeypatch, ratio):
    from quintessentia_cli.unified_runtime import QuintessentiaUnifiedEngine
    def unexpected_model_lookup(*args, **kwargs):
        pytest.fail("invalid slice ratio reached model lookup or pool reservation")
    monkeypatch.setattr(model_source, "resolve_model_dir", unexpected_model_lookup)
    with pytest.raises(ValueError, match="puzzle_slice_ratio"):
        QuintessentiaUnifiedEngine(device="cpu", puzzle_overlay=True, puzzle_slice_ratio=ratio)


def test_unsupported_checkpoint_is_rejected_before_pool_or_constructor(monkeypatch, tmp_path):
    events = []
    def reject(*args, **kwargs):
        events.append("model-check")
        raise model_source.UnsupportedModelError("missing architecture")
    monkeypatch.setattr(model_source, "resolve_model_dir", reject)
    class Engine:
        @_validate_model_before_pool
        def __init__(self, model_dir=None, quintessentia_root=None, allow_download=False):
            events.append("would-reserve-pool")
    with pytest.raises(model_source.UnsupportedModelError, match="architecture"):
        Engine(tmp_path)
    assert events == ["model-check"]


def test_validated_path_is_forwarded_without_changing_other_arguments(monkeypatch, tmp_path):
    calls = []
    def resolve(model, root, allow_download):
        calls.append((model, allow_download))
        return tmp_path
    monkeypatch.setattr(model_source, "resolve_model_dir", resolve)
    class Engine:
        @_validate_model_before_pool
        def __init__(self, model_dir=None, quintessentia_root=None, allow_download=False, ram_pool="auto"):
            self.model_dir, self.pool = model_dir, ram_pool
    eng = Engine("org/model", allow_download=True, ram_pool="9GiB")
    assert calls == [("org/model", True)]
    assert eng.model_dir == tmp_path and eng.pool == "9GiB"


def test_cli_rejects_unsupported_local_model_before_gpu_planning(monkeypatch, tmp_path):
    from quintessentia_cli import cli
    events = []
    def reject(*args, **kwargs):
        events.append("model-check")
        raise model_source.UnsupportedModelError("unsupported architecture")
    def unwanted_plan(*args, **kwargs):
        pytest.fail("unsupported checkpoint reached GPU planning")
    monkeypatch.setattr(cli, "resolve_model_dir", reject)
    monkeypatch.setattr(cli, "resolve_auto_v4_plan", unwanted_plan)
    args = cli.build_parser().parse_args(["ask", "--model", str(tmp_path), "Hi"])
    with pytest.raises(model_source.UnsupportedModelError):
        cli._engine_from_args(args)
    assert events == ["model-check"]
