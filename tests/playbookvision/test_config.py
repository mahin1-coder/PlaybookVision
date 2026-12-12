import pytest

from playbookvision.config import load_config


def test_configuration_paths_are_relative_to_yaml(tmp_path):
    config = tmp_path / "custom.yaml"
    config.write_text(
        "court:\n  calibration: anchors.json\n  model: court.pt\ndetect:\n  model: custom.pt\n"
    )
    loaded = load_config(config)
    assert loaded["court"]["calibration"] == str(tmp_path / "anchors.json")
    assert loaded["court"]["model"] == str(tmp_path / "court.pt")
    assert loaded["detect"]["model"] == str(tmp_path / "custom.pt")


@pytest.mark.parametrize(
    "content",
    [
        "court: false",
        "video:\n  max_frames: 0",
        "plays:\n  min_cluster_size: 1",
        "teams:\n  colors: [blue, red]",
    ],
)
def test_invalid_configs_fail_with_clear_error(tmp_path, content):
    config = tmp_path / "bad.yaml"
    config.write_text(content)
    with pytest.raises(ValueError):
        load_config(config)


def test_partial_team_config_keeps_automatic_model_identifiers(tmp_path):
    path = tmp_path / "teams.yaml"
    path.write_text("teams:\n  names: [Blue, Gold]\n")
    cfg = load_config(path)
    assert cfg["detect"]["model"] == "pbv-player-v1.pt"
    assert cfg["detect"]["ball_model"] == "yolo11n.pt"
    assert cfg["teams"]["names"] == ["Blue", "Gold"]
