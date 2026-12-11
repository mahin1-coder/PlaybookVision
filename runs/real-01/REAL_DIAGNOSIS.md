# SportsMOT real-footage diagnosis — unavailable

Step 0 stopped because the two permitted public mirrors lack `splits_txt/basketball.txt`, and the official source was ineligible without an existing HF login. The source checks and exact errors are in [INPUT.md](INPUT.md) and [NEEDS_HUMAN.md](../../NEEDS_HUMAN.md).

## Shots

Not evaluated. No basketball-only corpus was acquired; no main-view percentage or 20-frame visual audit is available.

## Court

Not evaluated. No homography acceptance rate, line-intersection residual, or inspected court-overlay evidence is available. No manual calibration or keypoint label was invented.

## Detection and tracking

Not evaluated. Precision/recall at IoU 0.5, HOTA, MOTA, IDF1, ID switches, and unmatched-detection false positives are unavailable. No detector-output or GT box was fabricated.

## Teams

Not evaluated. No 50-crop contact sheet or team accuracy is available.

## Possessions and roles

Not evaluated. No real possession count or tactical clustering claim is available. The single-short-clip smoke-test limitation still applies after acquisition succeeds.

No computer-vision failure ranking can be supported before a real baseline exists. The current highest-impact blocker is source metadata/access, not an observed court or detection failure.
