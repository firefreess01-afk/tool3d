import pytest


@pytest.fixture(autouse=True)
def _no_real_auto_mask(monkeypatch):
    """Unit tests must never start the external mask tool (GPU, ~1 GB model download)."""
    import core.auto_mask as am

    def _blocked(*a, **kw):
        raise AssertionError("tests must not launch the real mask tool; pass runner= instead")

    monkeypatch.setattr(am, "_popen", _blocked)
