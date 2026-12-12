# Future annotation needs — no current setup blocker

No human login, footage download, court clicking or per-video configuration is required to run the released pipeline or produce the current deliverables.

Precise court-coordinate accuracy and reliable reconstruction across every broadcast are still unproven. The published court model frequently abstains, including the GT-backed NCAA game and all 18 extra unscored EVAL clips. Court coverage is a demonstrated generalization failure, not just unmeasured accuracy. To make stronger scientific claims, obtain independent ground-plane court annotations and evaluate on unseen games rather than using the model predictions as labels.

Prepared, **unlabeled** DEV pool: `/Volumes/Untitled/playbookvision-data/runs/real-01/court-labeling/images/` — 200 game-balanced frames, manifest and `INSTRUCTIONS.md` in its parent directory. No keypoints or fake negative labels were created. The pool was generated twice identically by `scripts/prepare_court_labeling.py`.

Next annotation work: mark the named visible planar landmarks following the instructions, keep occluded/unknown points unannotated, and separately obtain independent EVAL court labels that are never used for training/tuning. An elevated rim is not a ground-plane landmark. NBA/FIBA/college markings require explicit geometry treatment.

Longer possessions and validated offense/ball-event labels are also needed before claiming authentic recurring plays. Current short-clip clustering is a smoke test. This is future scientific validation work, not a manual step required for the present CLI/demo.
