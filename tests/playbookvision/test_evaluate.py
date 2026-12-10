import pandas as pd

from playbookvision.evaluate import count_id_switches


def test_identity_switch_count_uses_one_to_one_iou():
    gt, pred = [], []
    for frame in range(4):
        for identity in (0, 1):
            box = dict(x1=identity * 30, y1=0, x2=identity * 30 + 20, y2=40)
            gt.append(dict(frame=frame, gt_id=identity, **box))
            pred.append(
                dict(
                    frame=frame,
                    track_id=(identity if frame < 2 else identity + 10),
                    kind="player",
                    **box,
                )
            )
    result = count_id_switches(pd.DataFrame(pred), pd.DataFrame(gt))
    assert result["id_switches"] == 2
    assert result["matched"] == 8
    assert result["misses"] == 0
