# Repository migration

The active repository is `/Users/m.mahin/Developer/PlaybookVision`, branch `codex/playbookvision`. The original `/Users/m.mahin/Documents/CAV` is retained as a backup. No history was rewritten or force-pushed.

The native iCloud download initially stalled on source files and Git objects. A public-origin clone plus exact object recovery allowed work to resume; the remaining original Git objects later materialized and were imported unchanged. `git fsck --full` now passes. The original tip `f1ee6c9354fb05360bb7734d237d7242e7922079` is an ancestor of the new work. The original staged index was copied, its tree restored, and checkpoint `291806d` committed after the recovered tests passed.

The old generated virtual environment was rebuilt with Python 3.11 in the new location. Some old environment files remained iCloud placeholders at the last check; this is not a byte-for-byte copy of that generated environment. All tracked project source and original reachable history have been recovered. The original source, fixture, and backup were not replaced or deleted.

Synthetic fixture SHA-256: `375d2317ec8257428fea4c1aec5c5de5ca57018bb6fa139fa62fc88505a4fdd5`. It is a test fixture, never a real-footage result.

Detailed diagnostics: `/Volumes/Untitled/playbookvision-data/runs/real-01/migration/`. Heavy outputs remain external.
