# Needs human: overnight real-footage run was blocked at preflight

## 1. No real game clip (blocking)

`~/playbookvision-data/` does not exist, so the run has no real broadcast footage. The only video in the repo is the synthetic fixture `data/sample.mp4` (SHA-256 `375d2317ec8257428fea4c1aec5c5de5ca57018bb6fa139fa62fc88505a4fdd5`). The brief rules that out as a substitute, and I did not download footage.

**To do:** create `~/playbookvision-data/` and put the clip there as `real_game_01.mp4`. A single continuous broadcast segment of 3–10 minutes with mostly main-camera view is ideal: the 60/40 DEV/EVAL split needs several possessions in each half.

## 2. `codex` CLI not installed or not on PATH (blocking for an unattended run)

`codex exec` could not be found. Install it, or make sure it is on the PATH of a non-interactive zsh, before the next overnight run. Check with `zsh -lc 'which codex'`.

## 3. Disk headroom (warning)

13 GiB free, and the volume is 93% full. A full 1080p run with overlays, contact sheets and a demo render can use several GB. Freeing space first is a good idea.

## Re-running

When items 1–2 are fixed, start the same supervisor brief again. Nothing from tonight needs to be undone.
