"""Guard the real-data training split against game leakage and invalid box labels."""

import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np


def test_player_training_reads_only_dev_and_keeps_games_together(tmp_path):
    spec = importlib.util.spec_from_file_location(
        "player_training", Path(__file__).parents[2] / "scripts/train_sportsmot_players.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    root = tmp_path / "data"
    root.mkdir()
    rows = []
    meta = []
    for name, game, partition in [
        ("v_a_c001", "v_a", "DEV"),
        ("v_a_c002", "v_a", "DEV"),
        ("v_b_c001", "v_b", "DEV"),
        ("v_c_c001", "v_c", "EVAL"),
    ]:
        rows.append(
            {
                "name": name,
                "game": game,
                "partition": partition,
                "mirror_split": "train",
                "gt_expected": True,
            }
        )
        meta.append(
            {
                "name": name,
                "seqinfo": {
                    "imwidth": "20",
                    "imheight": "10",
                    "seqlength": "2",
                    "imdir": "img1",
                    "imext": ".jpg",
                },
            }
        )
        if partition == "EVAL":
            continue  # Reading this missing data would fail the test.
        folder = root / "train" / name
        (folder / "img1").mkdir(parents=True)
        (folder / "gt").mkdir()
        cv2.imwrite(str(folder / "img1/000001.jpg"), np.zeros((10, 20, 3), np.uint8))
        (folder / "gt/gt.txt").write_text(
            "1,1,1,1,4,6,1,1,1\n1,2,-4,-2,6,4,1,1,1\n1,3,30,30,5,5,1,1,1\n"
        )
    (root / "game-split.json").write_text(json.dumps({"sequences": rows}))
    (root / "basketball-metadata.json").write_text(json.dumps(meta))
    out = tmp_path / "prepared"
    result = module.prepare(root, out)
    assert result["EVAL_training_frames"] == 0
    assert set(result["training_games"]).isdisjoint(result["validation_games"])
    assert {r["sequence"] for r in result["records"]} == {"v_a_c001", "v_a_c002", "v_b_c001"}
    assert len({r["internal_partition"] for r in result["records"] if r["game"] == "v_a"}) == 1
    for file in (out / "labels").rglob("*.txt"):
        boxes = np.loadtxt(file, ndmin=2)
        assert len(boxes) == 2
        assert ((boxes[:, 1:] >= 0) & (boxes[:, 1:] <= 1)).all()
    assert all(
        not Path(line).name.startswith("._")
        for part in ["train", "val"]
        for line in (out / f"{part}.txt").read_text().splitlines()
    )
