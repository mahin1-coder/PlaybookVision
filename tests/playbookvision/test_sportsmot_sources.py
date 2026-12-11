import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/check_sportsmot_sources.py"
SPEC = importlib.util.spec_from_file_location("sportsmot_sources", SCRIPT)
module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(module)


def test_no_official_access_without_existing_login(monkeypatch):
    visited = []

    def inspect(repo, token=None):
        visited.append((repo, token))
        return dict(usable_category_map=False)

    monkeypatch.setattr(module, "inspect_source", inspect)
    result = module.check_sources()
    assert [repo for repo, _ in visited] == list(module.PUBLIC_SOURCES)
    assert result["selected_source"] is None
    assert result["attempts"][-1]["skipped"]


def test_first_working_source_stops_later_attempts(monkeypatch):
    visited = []

    def inspect(repo, token=None):
        visited.append(repo)
        return dict(usable_category_map=True)

    monkeypatch.setattr(module, "inspect_source", inspect)
    assert module.check_sources("existing-token")["selected_source"] == module.PUBLIC_SOURCES[0]
    assert visited == [module.PUBLIC_SOURCES[0]]


def test_official_is_attempted_only_with_existing_token(monkeypatch):
    visited = []

    def inspect(repo, token=None):
        visited.append((repo, token))
        return dict(usable_category_map=repo == module.OFFICIAL_SOURCE)

    monkeypatch.setattr(module, "inspect_source", inspect)
    assert module.check_sources("existing-token")["selected_source"] == module.OFFICIAL_SOURCE
    assert visited[-1] == (module.OFFICIAL_SOURCE, "existing-token")


@pytest.mark.parametrize(
    "text", ["", "../football", "v_game_c001\nv_game_c001", "<html>login</html>"]
)
def test_invalid_category_maps_cannot_select_footage(text):
    with pytest.raises(ValueError):
        module.parse_basketball(text)


def test_valid_split_keeps_exact_sequence_identifiers():
    assert module.parse_basketball("v_game-with_under_c001\nv_other_c002\n") == [
        "v_game-with_under_c001",
        "v_other_c002",
    ]
