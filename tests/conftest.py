import pytest


@pytest.fixture(autouse=True)
def _no_real_auto_mask(monkeypatch):
    """Unit tests must never start the external mask tool (GPU, ~1 GB model download)."""
    import core.auto_mask as am

    def _blocked(*a, **kw):
        raise AssertionError("tests must not launch the real mask tool; pass runner= instead")

    monkeypatch.setattr(am, "_popen", _blocked)


@pytest.fixture(autouse=True)
def _no_real_view_judge(monkeypatch):
    """Unit tests must never spend the user's vision-model allowance; pass ask= instead."""
    import core.view_orient as vo

    monkeypatch.setattr(vo, "default_asker", lambda *a, **k: None)
