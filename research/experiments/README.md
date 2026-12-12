# Frozen real-footage experiments

These are runtime-source patches and hashes, not datasets or model weights. Every patch starts from the immutable stage-8 baseline commit `4d91f4bd51d9402b646e7a42e9beb89ffc167092`. They are independent patches; do not apply them sequentially.

`scripts/export_experiments.py` created each patch, applied it to a fresh baseline source copy, and checked every reconstructed byte against the frozen experiment. The export was repeated with identical results. The embedded upstream KaliCalib code/license is intentionally preserved verbatim, including whitespace.

| Snapshot | Change | Global detector configuration |
|---|---|---|
| round2 | Published KaliCalib planar-grid anchors, bounded floor-flow propagation, evidence gates; image tracking survives calibration abstention | Original COCO YOLO11n, 1280, confidence 0.25 |
| round3 | Round2 plus verified shared model-download helpers and reporting/failure-handling repairs | DEV-trained player checkpoint, separate original COCO ball detector; native 640 selected using DEV only, confidence 0.25 |
| round4 | Round3 plus preserved low-score association evidence and occupancy cap after ByteTrack | Same trained checkpoint and 640 input; primary detection 0.25, association 0.12 |

The preliminary round3 1280-resolution DEV sweep was stopped after its integration check. It never reached EVAL. A fixed 100-frame DEV comparison selected the native 640 training size; all successful/failing attempts and exact results are recorded in DECISIONS.md and FINAL_REPORT.md. A candidate's presence here does not mean it passed the acceptance gate.

The trained player checkpoint SHA-256 is `7dab6c646ddd7776e7ecd5c2eb226e08cf5ec70b398ae9b504341a84c21f1bf0`. Published upstream court weights and original COCO weights retain their separate hashes/notices. No EVAL data selected the player weights or input size. Check the final report for which candidate was actually kept.

To reconstruct a variant, create a separate checkout at the baseline commit and apply the corresponding patch from this directory with `git apply`. Install its declared runtime, set `PYTHONPATH` to that checkout's `src`, and use `scripts/run_sportsmot_corpus.py` from the final checkout to invoke its CLI. Pass one global experiment YAML to the entire cohort for the trained model and separate COCO ball model. Use `--device mps` to match this experiment; CPU/CUDA are different execution environments.

Exact cohort memberships are in `runs/real-01/SPLIT.md`. Metric definitions and commands are in `docs/REAL_EVALUATION.md`. `scripts/measure_corpus.py` scores every GT frame twice and requires identical outputs. Missing or failed clips are never excluded from the cohort. Court fit and automatic intersection residuals are diagnostics, not labeled calibration accuracy. Do not pool anonymous team identities across unrelated games.

The fourth-trial association policy was rejected on EVAL. Its standalone regression fixture is `round4_association_regression.py`; it applies to the replayed round4 source and is intentionally separate from the accepted runtime test suite. The default retains the validated round3 strong-observation tracking policy.
