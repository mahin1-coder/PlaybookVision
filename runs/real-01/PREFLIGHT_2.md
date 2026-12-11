# Real-footage preflight

Recorded: 2026-12-10T22:59:56.796138-06:00

Result: **FAIL — stop before analysis**

| Check | Result | Evidence |
| --- | --- | --- |
| External volume mounted | PASS | /Volumes/Untitled |
| External project directory writable | PASS | Create/write/fsync succeeded; owned temporary probe removed |
| Mac free space >= 8 GB | PASS | 12700160000 bytes (12.700 GB); minimum 8000000000 bytes |
| Requested real clip exists | FAIL | /Volumes/Untitled/playbookvision-data/real_game_01.mp4 |
| Clip checksum differs from synthetic | FAIL | UNAVAILABLE: requested clip does not exist |
| Original synthetic fixture preserved | PASS | 375d2317ec8257428fea4c1aec5c5de5ca57018bb6fa139fa62fc88505a4fdd5 |

## Video metadata

Requested input: `/Volumes/Untitled/playbookvision-data/real_game_01.mp4`

SHA-256, duration, FPS, resolution and DEV/EVAL split are unmeasurable: input absent.
