# PlaybookVision release checkpoint

Active source: `/Users/m.mahin/Developer/PlaybookVision`, branch `codex/playbookvision`. The iCloud checkout is a preserved backup. No Kaggle jobs are running. The old expected single-clip path is `~/playbookvision-data/real_game_01.mp4`; it was superseded by the authorized SportsMOT acquisition.

Completed: recovered reachable Git history; downloaded and double-hash-verified 80 real basketball sequences and MP4s externally; fixed game split; complete baseline; four frozen fix rounds. Round 3 is selected. Rounds 1/2/4 were rejected (round 2 only as a standalone change). DEV-only player training, all 33 EVAL operational runs, official metrics, crop/overlay/video inspection, downstream smoke tests, CPU/MOV/cache/failure checks, wheel verification, and the final report/post are complete. All 63 local regression tests pass. See runs/real-01/FINAL_REPORT.md and DECISIONS.md for evidence.

Research limits: court acceptance is 9.53% on scored EVAL and 0% on 18 extra EVAL clips; no independent court accuracy, ball accuracy, validated possessions or real playbook. Two possession hypotheses yield zero usable five-role tensors. NEEDS_HUMAN.md lists future independent annotations; no manual setup is needed for the CLI.

Release delivery: render and inspect linkedin.mp4 / demo_DRAFT.mp4, commit final evidence, publish the new mahin1-coder/PlaybookVision repository and immutable models-v1 assets, verify fresh-cache downloads and GitHub CI. Update this checkpoint after publication. Never push the legacy CAV-camera origin or rewrite history. Nothing has been posted to LinkedIn.

Heavy data/output: `/Volumes/Untitled/playbookvision-data/`; run root `runs/real-01/` beneath it. The synthetic data/sample.mp4 is unchanged. Stop new work below 8,000,000,000 bytes Mac free space. The existing stash preserves a rejected DEV experiment; do not apply it as production code.
