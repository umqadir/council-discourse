import pytest

from pipeline import roster


@pytest.fixture(autouse=True)
def _no_saved_roster(tmp_path, monkeypatch):
    monkeypatch.setattr(roster, "MEMBERSHIP_CACHE", tmp_path / "no-saved-roster.json")
