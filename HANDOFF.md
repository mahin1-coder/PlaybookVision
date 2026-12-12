# Active PlaybookVision run

Work only in `/Users/m.mahin/Developer/PlaybookVision`, branch `codex/playbookvision`. The original iCloud checkout is a preserved backup. No Kaggle jobs are running.

Done: complete source/history recovery and Git verification; 80 real basketball sequences / 80 MP4s on the external drive, two identical full hash audits; fixed game split; immutable baseline on all 30 GT-backed clips. Full EVAL baseline and visual failure evidence are committed in REAL_DIAGNOSIS.md. DEV-only player training is complete; its checkpoint and provenance are external. All 63 current tests pass, including official metric fixtures. Replayable frozen-source patches are in research/experiments/.

Running: frozen round2 EVAL; native-640 round3 DEV; round4 ByteTrack-association DEV queued after round2 completes. Metric watchers recompute every complete cohort twice. The preliminary round3 1280 DEV run is checkpointed/stopped and must not be treated as a full cohort. All model thresholds and candidate choices are frozen before their EVAL measurement.

Next: evaluate the native player and association candidates on EVAL, enforce the strict non-regression gate and inspect images. Keep only accepted changes. Run downstream smoke tests and extra unscored held-out games, verify default MP4/MOV/CPU/cache behavior, render DRAFT/LinkedIn H.264 videos, generate FINAL_REPORT.md and LINKEDIN_POST.md, then publish a new PlaybookVision repository. Never push the legacy CAV-camera remote or rewrite history. Nothing has been posted to LinkedIn.

Heavy data/output: `/Volumes/Untitled/playbookvision-data/`; run root `runs/real-01/` beneath it. Keep `data/sample.mp4` synthetic and unchanged. Stop new work below 8,000,000,000 bytes Mac free space. Current package source is the unaccepted round4 candidate; do not present it as an improvement until the saved EVAL gate passes. Existing stash preserves an earlier rejected DEV experiment.
