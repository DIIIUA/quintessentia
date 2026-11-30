"""Windows wheels can ship a nonfunctional alternate NVRTC beside the normal DLL."""
from src.quintessentia_nvrtc import _windows_nvrtc_dlls


def test_prefers_canonical_nvrtc_not_unpaired_alternate(tmp_path):
    for name in ("nvrtc64_120_0.alt.dll", "nvrtc64_120_0.dll", "nvrtc-builtins64_126.dll", "nvrtc64_112_0.dll"):
        (tmp_path / name).touch()
    assert [p.name for p in _windows_nvrtc_dlls(tmp_path)] == ["nvrtc64_120_0.dll", "nvrtc64_112_0.dll"]


def test_alternate_alone_is_not_a_usable_canonical_compiler(tmp_path):
    (tmp_path / "nvrtc64_120_0.alt.dll").touch()
    assert _windows_nvrtc_dlls(tmp_path) == []
