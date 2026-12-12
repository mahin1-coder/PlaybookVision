# PlaybookVision — completed research release

Work only in `/Users/m.mahin/Developer/PlaybookVision`, branch `codex/playbookvision`. The original `/Users/m.mahin/Documents/CAV` checkout is a preserved backup. No Kaggle jobs or corpus/training jobs are running.

Completed: source/history migration and Git verification; 80 real SportsMOT basketball sequences/MP4s and two matching full hash audits; fixed game split; complete immutable baseline; four frozen fix rounds; DEV-only player training; all 33 EVAL operational runs; official TrackEval and visual evidence; downstream smoke tests; default CPU/MP4/MOV/cache/no-court checks; verified 0.2.0 wheel; FINAL_REPORT.md and the ready-to-paste LINKEDIN_POST.md. Round 3 is selected. Rounds 1/2/4 were rejected (round 2 as a standalone change). All 63 local tests and the initial fresh Linux CI test-and-wheel run pass.

Published: https://github.com/mahin1-coder/PlaybookVision and models-v1 release assets. An empty-cache public download verified all three default models, followed by an identical integrity pass. The legacy CAV origin push URL is disabled; no force push or history rewrite occurred. Final verification documents are committed/pushed normally after the initial source release. See runs/real-01/PUBLICATION.md.

Media: `/Volumes/Untitled/playbookvision-data/runs/real-01/linkedin.mp4` and byte-identical `demo_DRAFT.mp4`, a visually reviewed 62.067-second 1080p H.264 research showcase. Exact scores, DRAFT/selection notices, limitations and attribution are on screen. No LinkedIn post has been sent.

Scientific work pending: court acceptance is only 9.53% on scored EVAL and 0% on 18 extra EVAL clips. Court/ball accuracy has no independent labels; identity continuity and team assignment still fail. Two possession hypotheses yield zero complete role tensors and no real plays. NEEDS_HUMAN.md lists the prepared 200-frame unlabeled DEV pool and future independent validation needs. No manual setup is required to run the CLI.

All heavy output remains under `/Volumes/Untitled/playbookvision-data/`. The synthetic data/sample.mp4 is unchanged. Stop new work below 8,000,000,000 bytes Mac free space. Existing stash@{0} preserves an earlier rejected DEV experiment; do not apply it as production code. Nothing touches tornado-data.
