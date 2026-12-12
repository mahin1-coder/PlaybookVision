"""One formatting source for the report, final video card, and post."""


def headline_lines(metrics):
    t = metrics["tracking"]
    return [
        f"EVAL: {metrics['sequences']} clips / {metrics['games']} held-out games / {metrics['frames']} frames",
        f"Detection @ IoU 0.5: precision {100 * metrics['detection_precision_iou_05']:.2f}% | recall {100 * metrics['detection_recall_iou_05']:.2f}%",
        f"Tracking: HOTA {t['HOTA']:.2f} | MOTA {t['MOTA']:.2f} | IDF1 {t['IDF1']:.2f} | ID switches {t['ID_switches']}",
        f"Court: {metrics['accepted_homography_percent_of_main']:.2f}% of main-view frames accepted; accuracy unverified",
    ]
