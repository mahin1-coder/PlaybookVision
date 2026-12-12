# PlaybookVision decisions

Entries are chronological; later decisions supersede earlier handoff/stop and source-failure records. The active checkout is `/Users/m.mahin/Developer/PlaybookVision`. The current goal authorizes a new GitHub publication after validation; the legacy CAV-camera origin must never be pushed.

1. **Preserve the existing CAV app.** Add the requested package at `src/playbookvision/`, an editable `pyproject.toml`, and independent `requirements-playbookvision.txt`. The root `requirements.txt` includes those dependencies alongside the original CAV dependencies. Setup and operating instructions are in `docs/PLAYBOOKVISION.md`, linked from the root README.
2. **Use free local computation only.** No paid APIs or external account writes. Model inference is lazy and supports CPU/CUDA. Temporary verification packages were installed in `/private/tmp/pbv-deps`; normal users should install the declared dependencies in a virtual environment.
3. **Synthetic footage must exercise image processing.** `data/sample.mp4` was absent. The fixture generator creates a perspective court, ten moving colored players, a ball, camera pans, and intervening camera cuts. The explicit `detect.backend: synthetic` uses connected components on decoded colored pixels because a person detector trained on COCO cannot recognize drawn rectangles. It never reads ground truth. Real broadcasts default to YOLO11 nano person/sports-ball detection.
4. **Manual anchors are valid input, not injected output.** The synthetic config supplies clicked-equivalent court landmarks at the start of each main-view segment. The pipeline estimates its own homographies and propagates them with ORB matches and RANSAC. Ground-truth coordinates and homographies are held separately for evaluation. Unseeded Hough/template registration is additionally checked directly against the known synthetic court.
5. **Classical first, trained pose later.** The default court method is classical Hough/intersection/template matching. ORB/RANSAC propagates calibrated frames; forward/backward optical flow is the fallback. The optional pose path includes 27 named court landmarks, annotation/export, YAML, and a training script. Human-pose pretrained weights cannot directly register a court.
6. **Conservative observations.** Do not invent ten visible players or a ball on every frame. Keep observed and short-gap-interpolated rows, validity flags, and exclusion reasons. Camera cuts reset identities; within-shot LAB/spatial stitching reduces fragmentation without claiming jersey-number identity.
7. **Anonymous colors need identity anchors.** Optional RGB jersey references map clusters to team names. Without them, names map to anonymous dark-to-light jersey clusters. The mapping is recorded for review.
8. **NBA feet and orientation.** Physical tracking stays in the source court convention. Separate possession coordinates rotate left-attacking plays 180 degrees so offense attacks right. The airborne ball is only a ground-plane estimate.
9. **Possessions and actions are heuristics.** Half-court geometry, sustained decisions, and optional ball/clock evidence define observable offensive segments. Cut boundaries can split statistical possessions. Action proximity tags and tactical names are review aids, not validated recognition.
10. **Clustering and prototypes.** Default HDBSCAN uses a precomputed sum of five role-wise DTWs; average-linkage agglomerative clustering is available. Cluster each offense team separately. Use a real member medoid rather than averaging incompatible motions. Shorter qualifying possessions are time-normalized and retain source sample frames.
11. **Reproducibility and failure behavior.** SHA-256 manifests cover source video, explicit local assets, config, code, and every stage output. Incomplete stages have no completion marker. Configuration changes conservatively invalidate caches. Bare built-in YOLO identifiers remain stable after first-download weights appear in the working directory.
12. **Rendering.** Default output is silent 1920×1080 MP4 with `mp4v`, original video on the left, physical court/trails on the right, then medoid diagrams. MP4 satisfies the requested GIF/MP4 diagram option. Full-court whiteboard diagrams retain role numbers through player crossings.
13. **Package compatibility.** Pin `supervision==0.26.1` to retain `sv.ByteTrack`. Keep the numerical stack version ranges in package dependencies. Initial verification needed missing `defusedxml`, `numba/llvmlite`, and a compatible scikit-learn; all installed successfully. An initial wheel build without isolation lacked the host wheel command; the declared isolated build succeeded.
14. **Eight-step commit record.** The complete autonomous brief arrived after the initial implementation. The first checkpoint includes that executable baseline; seven subsequent commits harden and validate the requested stages in order. Each checkpoint runs pytest and the full pipeline on `data/sample.mp4`, updates progress, and records a clear step commit.
15. **Small-ball association.** Final explicit ball-coverage checks exposed 69.8% tracking coverage at 8 FPS despite 100% detection coverage. Decoded 5–8 pixel ball boxes moved 4–6 pixels per frame and failed ByteTrack's IoU matching. Pad ball boxes by a configurable 8 pixels for association only; retain original boxes for output and court projection. Keep the strict coverage check to prevent recurrence.


16. **External-drive overnight preflight (2026-12-10).** The new authorized source is `/Volumes/Untitled/playbookvision-data/real_game_01.mp4`; all heavy results belong on that external drive. Two executions of `scripts/real_preflight.py` confirmed that the volume is mounted and writable and the Mac is above its space floor, but the specified clip is absent. The explicit stop-at-preflight rule takes precedence over baseline, fixes, downstream processing, and rendering. Do not substitute the intact synthetic fixture, invent EVAL numbers, or claim a LinkedIn-ready real-footage demonstration. No application thresholds or pipeline code were changed. Added a reproducible preflight utility and small reports only; no new pipeline/test workloads were launched after the hard preflight failure. The requested LinkedIn video/caption remain contingent on a completed real run, and no push is authorized during this run.

17. **SportsMOT acquisition gate (2026-12-11).** The user now authorizes downloading basketball footage from an ordered source list, superseding the previous no-download rule. Direct file requests and independent directory-tree requests show `splits_txt/basketball.txt` missing from both public mirrors; repeated source-check executions confirm this. The HF repository-info response was capped and therefore was not used as proof of complete file absence. The required category map was not reconstructed from an unofficial sample or public search snippet. The official gated source was not attempted because no existing HF login was found, as required by the user. No media/GT payload was downloaded. The explicit stop-on-source-failure condition prevents baseline, evaluation, fixes, and LinkedIn production. A future game-level split will use seed 42 and group complete video-ID prefixes; no memberships or EVAL measurements have been invented. The prospective credit and license/citation references are recorded in INPUT.md. No posting, dataset redistribution, or GitHub push occurred.


## Autonomous real-footage run: recovery and source acquisition

These records will be appended to the new repository's DECISIONS.md after the complete iCloud copy and Git verification. No application source changes are being made in the old backup.

- The latest user instruction authorizes migration to ~/Developer/PlaybookVision and eventual GitHub publication, superseding earlier stop/handoff and never-push instructions. Publication remains pending validation and a review for private data. No history rewriting or force push is allowed.
- A successful brctl/Foundation download acknowledgement is not proof of materialization. Completion requires no dataless flags, actual readable content, a complete copy including .git, git fsck, and git status.
- Native download requests, Finder Keep Downloaded/Download Now, and bounded raw/coordinated reads were tried. Bulk reads produced timeouts and were stopped. The current-user bird and fileproviderd services were restarted gracefully, followed by one graceful current-user cloudd restart; no account, security setting, sync database, stored file, or dataless flag was removed or reset. Hydration progress is logged in migration/migration.jsonl.
- The public official MCG-NJU/SportsMOT GitHub tree was fetched successfully. It contains no splits_txt/basketball.txt. Its README describes the expected directory layout and generic train examples, which are not an authoritative basketball-category list. The exact requested raw basketball list returns HTTP 404.
- Used the newly authorized visual fallback: retrieve one first-frame preview per public mirror sequence, compute fixed floor-HSV/line features, inspect every contact-sheet tile, persist every sport decision with preview SHA256 and visual basis, and inspect ten seeded selections at full resolution. Indoor-court heuristics also fire on volleyball; visual sport decisions take precedence. This is sport categorization, not court keypoint labeling.
- Hellfire98/sportsmot exposes all sequence metadata, but many image resolves redirect to missing CDN content (HTTP 404). Cache-busting and main/pinned revisions did not repair the tested missing image. The previously authorized public Lekim89/sportsmot mirror returns the matching LFS object successfully. Missing previews and full basketball sequences therefore use Lekim89 at pinned revision 2993b47d4369fa70ea70afc8bc63b5964e556a81. Provenance is retained per file.
- Only basketball receives full sequence downloads. Other sports have only the explicitly authorized first-frame classification previews; no complete football or volleyball sequence is acquired.
- Group by complete video ID before the final _cNNN suffix, shuffle sorted unique game IDs with seed 42, and assign first round(0.6*n) games to DEV. Never split neighboring clips from a game between partitions. Official test sequences have no GT in the mirror; keep them for unscored robustness/demo only and clearly separate them from quantitative GT-backed EVAL results.
- Retain every original frame. Convert to H.264 MP4 at seqinfo.ini frameRate using the reputable imageio-ffmpeg PyPI binary installed on the external drive. Verify frame count, frame rate and opening decode; record SHA256 and dimensions. Do not overwrite data/sample.mp4.
- Treat support for arbitrary MP4/MOV as an interface and graceful-failure requirement, not a claim of accurate reconstruction on every possible broadcast. Invalid/unsupported court registration must remain visible and must not generate fabricated court positions.
- All heavy outputs, dataset files, conversion temporaries and operational migration records stay under /Volumes/Untitled/playbookvision-data. Stop new work if Mac free space falls below 8,000,000,000 bytes. /Volumes/Untitled/tornado-data is untouched.

- DEV video inspection (v_2j7kLB-vEEk_c001) found dark court markings and gray/black referee shirts. Existing white-line and striped-referee assumptions are hypotheses for baseline failures; preserve baseline measurements and avoid per-video threshold changes. Details in DEV_VIDEO_REVIEW.md.

- Anonymous HF resolver quota was observed as 3000 requests per 300 seconds. The first pass left missing frames after HTTP 429 retries; retain its error report, resume from SHA256-verified files, limit requests globally to eight per second, and honor shared Retry-After/RateLimit reset cooldowns. Reference: https://huggingface.co/docs/hub/en/rate-limits . No account creation or quota circumvention.
- FileProvider read-only consistency check exited 65 and reported snapshot/reconciliation inconsistencies. Despite a CAV path argument, the output refers to a larger provider domain; do not run a broad repair that might modify unrelated Documents files. Preserve diagnostics externally.

- Native full hydration did not complete. Recovered the original public base (mahin1-coder/CAV-camera), restored readable loose objects, reconstructed nine original commit objects and two tests trees only after exact SHA-1 matches, and verified full reachable history through 4d91f4bd51d9402b646e7a42e9beb89ffc167092 with git fsck. All PlaybookVision package and test sources are restored in ~/Developer/PlaybookVision. No original commit or backup was changed.
- Work uses a temporary codex/playbookvision-recovery branch at that exact pipeline checkpoint while the later d91acb74db91844e8b88cf35983ad49f607ab676 and f1ee6c9354fb05360bb7734d237d7242e7922079 documentation commits remain unresolved. Do not claim a byte-for-byte full migration or finish the old staged checkpoint until pending contents are accounted for. Preserve the old repository.
- Freeze the baseline source at .baseline-source before making package changes; corpus jobs use that snapshot. The first actual full pbv run on DEV v_2j7kLB-vEEk_c001 completed. The recovered existing suite passed; log at external runs/real-01/tests/initial.log.
- External package installation stalled reading a wheel archive. Rebuilt a proper editable Python 3.11 environment under the non-iCloud repository instead. Dependencies are software, not output footage; heavy data/artifacts remain external. Mac free space remains above the required floor. Inference defaults to CPU; CUDA is unavailable, MPS is available. No model finetuning or per-video threshold adjustment has occurred.

- DEV visual inspection contradicts court acceptance: every inspected accepted overlay from v_2j7kLB-vEEk_c001 is grossly misaligned. Treat accepted flags and small internal residuals as unvalidated; do not claim court-coordinate accuracy. Labels and images are saved under the run diagnostics directory. The twenty blind shot-sheet frames were visually main-court views.

- Runtime choice was made on DEV only, before EVAL scores: the same fixed model/settings/frame yielded equal raw detection counts on CPU and MPS in two repeated timing passes, with MPS substantially faster. Retain the original default-CPU full DEV run and partial CPU corpus under baseline/. Run the complete primary baseline and every fix comparison with explicit --device mps under baseline-mps/ and separate version directories. This is an execution-device choice, not threshold or model tuning on EVAL. CPU execution remains supported and tested; CUDA is unavailable on this Mac.


## Migration completion and DEV rejection

- Original Git objects eventually hydrated. Imported their exact bytes, restored the original `codex/playbookvision` tip f1ee6c9, and verified its reachable history with `git fsck --full`. Restored the original staged checkpoint from a copied index and committed it in the new location after all 50 recovered tests passed. No commit was rewritten; the backup remains in Documents. A small number of old virtual-environment files remain iCloud placeholders; the new Python 3.11 environment was rebuilt independently instead of making execution depend on them. All source code and reachable Git history are available locally.
- Rejected the first court-validation candidate on DEV: accepted overlays remained visibly wrong despite projective-pole and floor-coverage checks. Kept its patch and outputs as failure evidence, not as the selected implementation. The frozen baseline continues from exact build commit 4d91f4b.
- Testing the published train-only KaliCalib calibration model on DEV only. No self-created court keypoint labels, no copied mean/default camera calibration, and no claims of accuracy from fitting residuals. No EVAL model decisions have been made.

## Court-model feasibility checks

- The explicitly AGPL-licensed koppolusameer nano model emits 48 slots but does not publish their court-location map. The public dataset API requires authentication. Do not infer or invent landmark meanings from pictures; do not adopt this model without an authoritative schema.
- Tested the published AnzeZ 33-point model with the documented Roboflow MIT geometry. It is not reliable on the fixed SportsMOT DEV probe, at either 960 or native 640 image size. Its weights have no explicit model-card license; preserve only external research artifacts and do not redistribute or select it as the default.
- KaliCalib uses published CeCILL-2.1 source and train-only weights with a fully defined planar grid. Its DEV predictions are often poor as well. Investigate high-consensus automatic anchors with physical/line validation; do not count every RANSAC fit as a usable camera.

## Frozen automatic-calibration candidate (round 2)

- Court model: CEA-LIST/KaliCalib train-only `model_test.pth`, original source commit `3b3f52b59e8e38e155ba7e9c681281d44748c173`, SHA-256 `d3718c40a06cbaf6beb14b669755866b2d7766a9258d431f44521a208951752c`. Original unmodified network and CeCILL-2.1 license retained. The field grid uses published geometry, not invented keypoint labels.
- Freeze acceptance before EVAL: at least 12 model-grid inliers, existing 0.6 minimum inlier ratio and 2.5 ft maximum internal residual; physically convex finite court footprint without a projective pole; at least 200 visible template pixels, 0.8 projected-floor precision, 0.4 floor coverage, and 0.6 edge support within four pixels at 640-pixel width. These are necessary consistency checks, not proof of accuracy. Probe once per second; propagate on floor features with forward/backward optical-flow validation for at most two seconds from a model anchor. Report rejected coverage.
- Preserve image-space player tracking when calibration abstains; NaN court coordinates remain invalid and optional world-space ID stitching does not compare nonfinite values. No detector confidence or referee threshold was changed.
- The preliminary DEV FIBA run shows plausible coarse floor alignment and obvious NBA/FIBA line-template mismatch. Preserve its overlays. It is exploratory because source files changed between stages; the corpus comparison instead uses immutable `.candidate-round2` and its external source manifest. Baseline uses `.baseline-source`.
- Full candidate regression suite passed, including all recovered tests. A strict team-fitting API still raises its specific lack-of-evidence error; the CLI pipeline retains unknown-team tracks for that known condition. MOV/no-court handling has a direct CLI test. No claim that every broadcast will calibrate successfully.
- Candidate selection remains conditional on the stated EVAL no-regression gate. No EVAL metrics have yet been inspected to choose its vision thresholds.
- Publication target is a new `mahin1-coder/PlaybookVision` repository under the original repository owner. The latest explicit publish request supersedes earlier no-push instructions; do not push to the legacy CAV-camera repository or rewrite history. Core code will be AGPL-3.0-or-later, with upstream modules retaining their own notices. No footage, annotations, weights, virtual environments or heavy outputs will be published.

## First-run model acquisition repair

- The unconfigured Python CA store rejected the official public court-model download on this Mac. Reproduced the original failure from the frozen candidate twice with the repo's model-download check script. The repaired downloader uses the configured/system CA bundle and keeps TLS verification enabled. Both default models then downloaded successfully, matched pinned published SHA-256 values, and passed two identical verification runs.
- Use unique temporary files and atomic rename for shared model caches. Failed integrity checks preserve existing files; concurrent downloads have direct regression tests. Default player weights live in `PBV_MODEL_DIR` or the run-adjacent cache rather than the repo working directory.
- Translate numeric CUDA device indexes into PyTorch's `cuda:N` syntax for the court network. CUDA execution cannot be tested on this Mac; CPU and MPS are the available execution paths.
- These setup/provenance repairs were made after the vision candidate was frozen. They do not change its model bytes, thresholds or predictions; corpus jobs continue using their immutable snapshots and already verified external weights. No EVAL score was used to choose this repair.

## DEV-only player-detector experiment

- DEV measurements show that generic COCO person detections include many spectators and sideline people; the image-space fallback alone does not solve identity continuity. Test an on-court player detector using the public SportsMOT DEV boxes, not new manual labels.
- Separate internal validation by game with fixed seed 42. Training games: v_4LXTUim5anY, v_4r8QL_wglzQ, v_BgwzTUxJaeU. Internal validation: v_2j7kLB-vEEk. No EVAL frame or result selects weights or hyperparameters. Keep the original confidence thresholds for comparison.
- Fixed recipe: official YOLO11n initialization, 20 epochs maximum, patience 5 on internal DEV validation, 640-pixel training size, batch 2, workers 0, no image cache, seed 42, deterministic setting, AMP disabled for the Mac. Published GT alone defines player labels. Derived images/labels and checkpoints stay under external runs/real-01/player-finetune.
- Use explicit train/val image lists so macOS AppleDouble sidecars cannot enter the dataset as images. Validate copied image hashes. A direct regression test checks that EVAL files are never read and all clips from a game stay together.
- Training may proceed concurrently with the remaining immutable baseline after the candidate DEV jobs release memory. This overlaps independent DEV work without changing the baseline or tuning on EVAL. Keep at most two model jobs active on this 8 GB Mac and enforce the disk floor before new training batches.

- The DEV player-training preparation was executed twice and produced identical manifests. Training/validation image lists exclude AppleDouble entries. A preliminary derived-image folder was moved into the prescribed external run tree before training; no original frame or GT file changed.
- Wheel building directly into exFAT produced a backend directory-discovery failure after archive creation. Retried on the new native repository filesystem, then copied the small wheel externally and verified the core and upstream license files inside it. This was a packaging/output-filesystem repair, not a vision change.

- Keep the tested NumPy 1.26 ABI (`numpy<2`) for this Python 3.11 release, matching the actual evaluation environment and legacy TrackEval integration. Added a public CPU CI workflow using synthetic data and the pinned official metric fixtures; no SportsMOT data or model downloads are needed by the tests.

## EVAL acceptance policy

- Before candidate EVAL scores are available, define the numeric gate: no decrease in detection precision or recall at the fixed operating point, HOTA, MOTA or IDF1; no increase in official ID switches or failed sequences; at least one strict improvement. Compare the identical full GT-backed EVAL cohort, with two matching measurement runs. Also inspect court overlays and the same blind team-crop audit; a numeric pass does not independently validate court accuracy.
- Court accepted-frame percentage is a coverage statistic, not an objective to maximize: rejecting demonstrably wrong homographies is allowed by the brief. Report the coverage cost, physical-geometry violations, and visual evidence explicitly. Do not treat a smaller fitting residual as proof of better court coordinates, or a zero-output camera as accurate.
- The separate player-detector training hypothesis was fixed on DEV before candidate EVAL scores. It uses the published labels, not self-created court annotations. Preserve all individual candidate results and avoid attributing a combined improvement to an unmeasured component.

<!-- SPORT_DECISIONS_START -->
## Complete sport-categorization decisions

Pinned metadata and first frames were obtained from the permitted public mirrors after the official public GitHub tree and README supplied no basketball sequence list. A fixed court-color / white-line heuristic proposed indoor-court candidates. Direct first-frame visual review decided the sport: every tile in all contact sheets was inspected; seeded full-resolution checks covered all three categories. The heuristic alone cannot distinguish basketball from volleyball. No player GT or EVAL performance was used to select a sport.

Basketball: court key/arcs/center geometry, basketball formations, hoop/backboard where visible. Volleyball: net, volleyball markings/formations and broadcast context. Football: grass pitch, markings and football formations. Each row below is an explicit visual decision. Only basketball receives full sequences; other sports retain categorization previews only.

| Index | Sequence | Mirror split | Visual sport | Full sequence acquired |
|---:|---|---|---|---|
| 0 | `v_-6Os86HzwCs_c001` | train | basketball | yes |
| 1 | `v_-6Os86HzwCs_c003` | train | basketball | yes |
| 2 | `v_-6Os86HzwCs_c007` | train | basketball | yes |
| 3 | `v_-6Os86HzwCs_c009` | train | basketball | yes |
| 4 | `v_1LwtoLPw2TU_c006` | train | volleyball | no |
| 5 | `v_1LwtoLPw2TU_c012` | train | volleyball | no |
| 6 | `v_1LwtoLPw2TU_c014` | train | volleyball | no |
| 7 | `v_1LwtoLPw2TU_c016` | train | volleyball | no |
| 8 | `v_1yHWGw8DH4A_c029` | train | football | no |
| 9 | `v_1yHWGw8DH4A_c047` | train | football | no |
| 10 | `v_1yHWGw8DH4A_c077` | train | football | no |
| 11 | `v_1yHWGw8DH4A_c601` | train | football | no |
| 12 | `v_1yHWGw8DH4A_c609` | train | football | no |
| 13 | `v_1yHWGw8DH4A_c610` | train | football | no |
| 14 | `v_2j7kLB-vEEk_c001` | train | basketball | yes |
| 15 | `v_2j7kLB-vEEk_c002` | train | basketball | yes |
| 16 | `v_2j7kLB-vEEk_c005` | train | basketball | yes |
| 17 | `v_2j7kLB-vEEk_c007` | train | basketball | yes |
| 18 | `v_2j7kLB-vEEk_c009` | train | basketball | yes |
| 19 | `v_2j7kLB-vEEk_c010` | train | basketball | yes |
| 20 | `v_4LXTUim5anY_c002` | train | basketball | yes |
| 21 | `v_4LXTUim5anY_c003` | train | basketball | yes |
| 22 | `v_4LXTUim5anY_c010` | train | basketball | yes |
| 23 | `v_4LXTUim5anY_c012` | train | basketball | yes |
| 24 | `v_4LXTUim5anY_c013` | train | basketball | yes |
| 25 | `v_ApPxnw_Jffg_c001` | train | volleyball | no |
| 26 | `v_ApPxnw_Jffg_c002` | train | volleyball | no |
| 27 | `v_ApPxnw_Jffg_c009` | train | volleyball | no |
| 28 | `v_ApPxnw_Jffg_c015` | train | volleyball | no |
| 29 | `v_ApPxnw_Jffg_c016` | train | volleyball | no |
| 30 | `v_CW0mQbgYIF4_c004` | train | volleyball | no |
| 31 | `v_CW0mQbgYIF4_c005` | train | volleyball | no |
| 32 | `v_CW0mQbgYIF4_c006` | train | volleyball | no |
| 33 | `v_Dk3EpDDa3o0_c002` | train | volleyball | no |
| 34 | `v_Dk3EpDDa3o0_c007` | train | volleyball | no |
| 35 | `v_HdiyOtliFiw_c003` | train | football | no |
| 36 | `v_HdiyOtliFiw_c004` | train | football | no |
| 37 | `v_HdiyOtliFiw_c008` | train | football | no |
| 38 | `v_HdiyOtliFiw_c010` | train | football | no |
| 39 | `v_HdiyOtliFiw_c602` | train | football | no |
| 40 | `v_dChHNGIfm4Y_c003` | train | volleyball | no |
| 41 | `v_gQNyhv8y0QY_c003` | train | football | no |
| 42 | `v_gQNyhv8y0QY_c012` | train | football | no |
| 43 | `v_gQNyhv8y0QY_c013` | train | football | no |
| 44 | `v_iIxMOsCGH58_c013` | train | football | no |
| 45 | `v_00HRwkvvjtQ_c001` | val | basketball | yes |
| 46 | `v_00HRwkvvjtQ_c003` | val | basketball | yes |
| 47 | `v_00HRwkvvjtQ_c005` | val | basketball | yes |
| 48 | `v_00HRwkvvjtQ_c007` | val | basketball | yes |
| 49 | `v_00HRwkvvjtQ_c008` | val | basketball | yes |
| 50 | `v_00HRwkvvjtQ_c011` | val | basketball | yes |
| 51 | `v_0kUtTtmLaJA_c004` | val | volleyball | no |
| 52 | `v_0kUtTtmLaJA_c005` | val | volleyball | no |
| 53 | `v_0kUtTtmLaJA_c006` | val | volleyball | no |
| 54 | `v_0kUtTtmLaJA_c007` | val | volleyball | no |
| 55 | `v_0kUtTtmLaJA_c008` | val | volleyball | no |
| 56 | `v_0kUtTtmLaJA_c010` | val | volleyball | no |
| 57 | `v_2QhNRucNC7E_c017` | val | football | no |
| 58 | `v_4-EmEtrturE_c009` | val | volleyball | no |
| 59 | `v_4r8QL_wglzQ_c001` | val | basketball | yes |
| 60 | `v_5ekaksddqrc_c001` | val | basketball | yes |
| 61 | `v_5ekaksddqrc_c002` | val | basketball | yes |
| 62 | `v_5ekaksddqrc_c003` | val | basketball | yes |
| 63 | `v_5ekaksddqrc_c004` | val | basketball | yes |
| 64 | `v_5ekaksddqrc_c005` | val | basketball | yes |
| 65 | `v_9MHDmAMxO5I_c002` | val | volleyball | no |
| 66 | `v_9MHDmAMxO5I_c003` | val | volleyball | no |
| 67 | `v_9MHDmAMxO5I_c004` | val | volleyball | no |
| 68 | `v_9MHDmAMxO5I_c006` | val | volleyball | no |
| 69 | `v_9MHDmAMxO5I_c009` | val | volleyball | no |
| 70 | `v_BgwzTUxJaeU_c008` | val | basketball | yes |
| 71 | `v_BgwzTUxJaeU_c012` | val | basketball | yes |
| 72 | `v_BgwzTUxJaeU_c014` | val | basketball | yes |
| 73 | `v_G-vNjfx1GGc_c004` | val | football | no |
| 74 | `v_G-vNjfx1GGc_c008` | val | football | no |
| 75 | `v_G-vNjfx1GGc_c600` | val | football | no |
| 76 | `v_G-vNjfx1GGc_c601` | val | football | no |
| 77 | `v_ITo3sCnpw_k_c007` | val | football | no |
| 78 | `v_ITo3sCnpw_k_c010` | val | football | no |
| 79 | `v_ITo3sCnpw_k_c011` | val | football | no |
| 80 | `v_ITo3sCnpw_k_c012` | val | football | no |
| 81 | `v_cC2mHWqMcjk_c007` | val | volleyball | no |
| 82 | `v_cC2mHWqMcjk_c008` | val | volleyball | no |
| 83 | `v_cC2mHWqMcjk_c009` | val | volleyball | no |
| 84 | `v_dw7LOz17Omg_c053` | val | football | no |
| 85 | `v_dw7LOz17Omg_c067` | val | football | no |
| 86 | `v_i2_L4qquVg0_c006` | val | football | no |
| 87 | `v_i2_L4qquVg0_c007` | val | football | no |
| 88 | `v_i2_L4qquVg0_c009` | val | football | no |
| 89 | `v_i2_L4qquVg0_c010` | val | football | no |
| 90 | `v_-9kabh1K8UA_c008` | test | basketball | yes |
| 91 | `v_-9kabh1K8UA_c009` | test | basketball | yes |
| 92 | `v_-9kabh1K8UA_c010` | test | basketball | yes |
| 93 | `v_-hhDbvY5aAM_c001` | test | football | no |
| 94 | `v_-hhDbvY5aAM_c002` | test | football | no |
| 95 | `v_-hhDbvY5aAM_c005` | test | football | no |
| 96 | `v_-hhDbvY5aAM_c006` | test | football | no |
| 97 | `v_-hhDbvY5aAM_c007` | test | football | no |
| 98 | `v_-hhDbvY5aAM_c008` | test | football | no |
| 99 | `v_-hhDbvY5aAM_c009` | test | football | no |
| 100 | `v_-hhDbvY5aAM_c011` | test | football | no |
| 101 | `v_-hhDbvY5aAM_c012` | test | football | no |
| 102 | `v_-hhDbvY5aAM_c600` | test | football | no |
| 103 | `v_-hhDbvY5aAM_c602` | test | football | no |
| 104 | `v_1UDUODIBSsc_c001` | test | football | no |
| 105 | `v_1UDUODIBSsc_c004` | test | football | no |
| 106 | `v_1UDUODIBSsc_c015` | test | football | no |
| 107 | `v_1UDUODIBSsc_c037` | test | football | no |
| 108 | `v_1UDUODIBSsc_c055` | test | football | no |
| 109 | `v_1UDUODIBSsc_c056` | test | football | no |
| 110 | `v_1UDUODIBSsc_c063` | test | football | no |
| 111 | `v_1UDUODIBSsc_c067` | test | football | no |
| 112 | `v_1UDUODIBSsc_c090` | test | football | no |
| 113 | `v_1UDUODIBSsc_c103` | test | football | no |
| 114 | `v_1UDUODIBSsc_c111` | test | football | no |
| 115 | `v_1UDUODIBSsc_c113` | test | football | no |
| 116 | `v_1UDUODIBSsc_c601` | test | football | no |
| 117 | `v_1UDUODIBSsc_c602` | test | football | no |
| 118 | `v_1UDUODIBSsc_c603` | test | football | no |
| 119 | `v_1UDUODIBSsc_c606` | test | football | no |
| 120 | `v_1UDUODIBSsc_c609` | test | football | no |
| 121 | `v_1UDUODIBSsc_c615` | test | football | no |
| 122 | `v_2BhBRkkAqbQ_c002` | test | basketball | yes |
| 123 | `v_2ChiYdg5bxI_c039` | test | football | no |
| 124 | `v_2ChiYdg5bxI_c044` | test | football | no |
| 125 | `v_2ChiYdg5bxI_c046` | test | football | no |
| 126 | `v_2ChiYdg5bxI_c058` | test | football | no |
| 127 | `v_2ChiYdg5bxI_c067` | test | football | no |
| 128 | `v_2ChiYdg5bxI_c072` | test | football | no |
| 129 | `v_2ChiYdg5bxI_c086` | test | football | no |
| 130 | `v_2ChiYdg5bxI_c115` | test | football | no |
| 131 | `v_2ChiYdg5bxI_c120` | test | football | no |
| 132 | `v_2ChiYdg5bxI_c128` | test | football | no |
| 133 | `v_2ChiYdg5bxI_c135` | test | football | no |
| 134 | `v_2ChiYdg5bxI_c136` | test | football | no |
| 135 | `v_2ChiYdg5bxI_c600` | test | football | no |
| 136 | `v_2ChiYdg5bxI_c601` | test | football | no |
| 137 | `v_2ChiYdg5bxI_c602` | test | football | no |
| 138 | `v_2Dnx8BpgUEs_c003` | test | volleyball | no |
| 139 | `v_2Dnx8BpgUEs_c005` | test | volleyball | no |
| 140 | `v_2Dnx8BpgUEs_c006` | test | volleyball | no |
| 141 | `v_2Dnx8BpgUEs_c007` | test | volleyball | no |
| 142 | `v_2Dw9QNH5KtU_c001` | test | volleyball | no |
| 143 | `v_2Dw9QNH5KtU_c003` | test | volleyball | no |
| 144 | `v_2Dw9QNH5KtU_c004` | test | volleyball | no |
| 145 | `v_2Dw9QNH5KtU_c007` | test | volleyball | no |
| 146 | `v_2Dw9QNH5KtU_c008` | test | volleyball | no |
| 147 | `v_2Dw9QNH5KtU_c012` | test | volleyball | no |
| 148 | `v_2Dw9QNH5KtU_c014` | test | volleyball | no |
| 149 | `v_2Dw9QNH5KtU_c018` | test | volleyball | no |
| 150 | `v_42VrMbd68Zg_c003` | test | basketball | yes |
| 151 | `v_42VrMbd68Zg_c004` | test | basketball | yes |
| 152 | `v_42VrMbd68Zg_c011` | test | basketball | yes |
| 153 | `v_42VrMbd68Zg_c012` | test | basketball | yes |
| 154 | `v_6OLC1-bhioc_c001` | test | basketball | yes |
| 155 | `v_6OLC1-bhioc_c003` | test | basketball | yes |
| 156 | `v_6OLC1-bhioc_c005` | test | basketball | yes |
| 157 | `v_6OLC1-bhioc_c007` | test | basketball | yes |
| 158 | `v_6OLC1-bhioc_c008` | test | basketball | yes |
| 159 | `v_6OLC1-bhioc_c009` | test | basketball | yes |
| 160 | `v_6OLC1-bhioc_c011` | test | basketball | yes |
| 161 | `v_6OLC1-bhioc_c012` | test | basketball | yes |
| 162 | `v_6OLC1-bhioc_c013` | test | basketball | yes |
| 163 | `v_6OLC1-bhioc_c014` | test | basketball | yes |
| 164 | `v_6oTxfzKdG6Q_c004` | test | basketball | yes |
| 165 | `v_6oTxfzKdG6Q_c015` | test | basketball | yes |
| 166 | `v_7FTsO8S3h88_c001` | test | basketball | yes |
| 167 | `v_7FTsO8S3h88_c004` | test | basketball | yes |
| 168 | `v_7FTsO8S3h88_c005` | test | basketball | yes |
| 169 | `v_7FTsO8S3h88_c006` | test | basketball | yes |
| 170 | `v_7FTsO8S3h88_c007` | test | basketball | yes |
| 171 | `v_7FTsO8S3h88_c008` | test | basketball | yes |
| 172 | `v_82WN8C8qJmI_c002` | test | basketball | yes |
| 173 | `v_82WN8C8qJmI_c003` | test | basketball | yes |
| 174 | `v_82WN8C8qJmI_c004` | test | basketball | yes |
| 175 | `v_82WN8C8qJmI_c005` | test | basketball | yes |
| 176 | `v_82WN8C8qJmI_c014` | test | basketball | yes |
| 177 | `v_8rG1vjmJHr4_c004` | test | volleyball | no |
| 178 | `v_8rG1vjmJHr4_c005` | test | volleyball | no |
| 179 | `v_8rG1vjmJHr4_c006` | test | volleyball | no |
| 180 | `v_8rG1vjmJHr4_c007` | test | volleyball | no |
| 181 | `v_8rG1vjmJHr4_c008` | test | volleyball | no |
| 182 | `v_8rG1vjmJHr4_c010` | test | volleyball | no |
| 183 | `v_9p0i81kAEwE_c002` | test | volleyball | no |
| 184 | `v_9p0i81kAEwE_c003` | test | volleyball | no |
| 185 | `v_9p0i81kAEwE_c006` | test | volleyball | no |
| 186 | `v_9p0i81kAEwE_c007` | test | volleyball | no |
| 187 | `v_9p0i81kAEwE_c008` | test | volleyball | no |
| 188 | `v_9p0i81kAEwE_c009` | test | volleyball | no |
| 189 | `v_9p0i81kAEwE_c010` | test | volleyball | no |
| 190 | `v_9p0i81kAEwE_c013` | test | volleyball | no |
| 191 | `v_9p0i81kAEwE_c014` | test | volleyball | no |
| 192 | `v_9p0i81kAEwE_c015` | test | volleyball | no |
| 193 | `v_9p0i81kAEwE_c018` | test | volleyball | no |
| 194 | `v_9p0i81kAEwE_c019` | test | volleyball | no |
| 195 | `v_A4OJhlI6hgc_c001` | test | basketball | yes |
| 196 | `v_A4OJhlI6hgc_c002` | test | basketball | yes |
| 197 | `v_A4OJhlI6hgc_c003` | test | basketball | yes |
| 198 | `v_A4OJhlI6hgc_c005` | test | basketball | yes |
| 199 | `v_A4OJhlI6hgc_c601` | test | basketball | yes |
| 200 | `v_BdD9xu0E2H4_c003` | test | basketball | yes |
| 201 | `v_BdD9xu0E2H4_c004` | test | basketball | yes |
| 202 | `v_BdD9xu0E2H4_c006` | test | basketball | yes |
| 203 | `v_BdD9xu0E2H4_c010` | test | basketball | yes |
| 204 | `v_BdD9xu0E2H4_c011` | test | basketball | yes |
| 205 | `v_BdD9xu0E2H4_c013` | test | basketball | yes |
| 206 | `v_DjtFlW2eHFI_c614` | test | football | no |
| 207 | `v_DjtFlW2eHFI_c616` | test | football | no |
| 208 | `v_aAb0psypDj4_c003` | test | volleyball | no |
| 209 | `v_aAb0psypDj4_c006` | test | volleyball | no |
| 210 | `v_aAb0psypDj4_c008` | test | volleyball | no |
| 211 | `v_aAb0psypDj4_c009` | test | volleyball | no |
| 212 | `v_aVfJwdQxCsU_c001` | test | basketball | yes |
| 213 | `v_aVfJwdQxCsU_c007` | test | basketball | yes |
| 214 | `v_aVfJwdQxCsU_c015` | test | basketball | yes |
| 215 | `v_bQNDRprvpus_c001` | test | basketball | yes |
| 216 | `v_bQNDRprvpus_c003` | test | basketball | yes |
| 217 | `v_bQNDRprvpus_c005` | test | basketball | yes |
| 218 | `v_bQNDRprvpus_c007` | test | basketball | yes |
| 219 | `v_bQNDRprvpus_c008` | test | basketball | yes |
| 220 | `v_bhWjlAEICp8_c003` | test | volleyball | no |
| 221 | `v_bhWjlAEICp8_c004` | test | volleyball | no |
| 222 | `v_bhWjlAEICp8_c006` | test | volleyball | no |
| 223 | `v_bhWjlAEICp8_c008` | test | volleyball | no |
| 224 | `v_bhWjlAEICp8_c009` | test | volleyball | no |
| 225 | `v_bhWjlAEICp8_c010` | test | volleyball | no |
| 226 | `v_bhWjlAEICp8_c014` | test | volleyball | no |
| 227 | `v_bhWjlAEICp8_c018` | test | volleyball | no |
| 228 | `v_czYZnO9QxYQ_c002` | test | volleyball | no |
| 229 | `v_czYZnO9QxYQ_c005` | test | volleyball | no |
| 230 | `v_czYZnO9QxYQ_c008` | test | volleyball | no |
| 231 | `v_czYZnO9QxYQ_c012` | test | volleyball | no |
| 232 | `v_czYZnO9QxYQ_c013` | test | volleyball | no |
| 233 | `v_czYZnO9QxYQ_c014` | test | volleyball | no |
| 234 | `v_czYZnO9QxYQ_c016` | test | volleyball | no |
| 235 | `v_czYZnO9QxYQ_c020` | test | volleyball | no |
| 236 | `v_foGDoBblREI_c002` | test | football | no |
| 237 | `v_foGDoBblREI_c008` | test | football | no |
| 238 | `v_iF9bKPWdZlc_c001` | test | football | no |
| 239 | `v_iF9bKPWdZlc_c003` | test | football | no |
<!-- SPORT_DECISIONS_END -->

- Product reporting policy: fewer than 20 complete role-aligned possessions is explicitly “insufficient data (N possessions)”; computed clusters remain available as smoke-test artifacts, but the default video does not present them as authentic recurring plays. Twenty is a conservative display floor, not a statistical validation criterion. No cross-game pooling of anonymous teams. Empty role centers now contain explicit NaNs instead of uninitialized memory.
- Automatic device selection now prefers CUDA, then available Apple MPS, then CPU. Corpus experiments already specify MPS explicitly, so this interface change does not change their inference device. CPU remains selectable. CLI completion explicitly warns when calibration abstains and metric court positions are unavailable.

- Acquisition accepted: all 80 visually classified basketball sequences, 67,635 original frames and 80 H.264 conversions are retained externally. Two complete hash passes matched 67,825 files (18,426,929,863 bytes), manifest SHA-256 c62ab205c914a190c31ea881180039bce979e5a6684c8ebba6836f29592cd50c; zero mismatches. INPUT.md and SPLIT.md replace earlier blocked source-check reports; historical source errors remain in source-discovery logs.

- Additional frozen-baseline EVAL visual inspection: NCAA v_00HRwkvvjtQ_c001 and FIBA AUS/USA v_5ekaksddqrc_c001 court-overlay contact sheets also show grossly displaced template geometry and large projective wedges. Reviews are saved alongside the overlays. These are failure witnesses, not a labeled court-accuracy metric; EVAL observations do not change the already frozen automatic-registration thresholds.

- Fixed acceptance gate before candidate EVAL results: require non-regression in full-cohort detection precision/recall, official HOTA/MOTA/IDF1, ID-switch count and pipeline failures, with at least one strict improvement. Also require non-regression on the fixed blind team-crop end-to-end score and shot spot check, then inspect court overlays. Court acceptance coverage itself is not maximized: rejecting demonstrably invalid matrices is allowed, and its coverage cost must be reported. Per-game results and any tradeoffs remain visible; this is an aggregate development gate, not proof of generalization.
- Round 3 was frozen before round-2 EVAL results: a single global player-detector change using published DEV boxes only, best checkpoint selected on a separate DEV game. Player confidence remains 0.25, inference size 1280; separate official COCO model supplies ball candidates. No EVAL-based hyperparameter or weight selection.

- DEV-only detector training finished all 20 scheduled epochs. Best checkpoint SHA-256 7dab6c646ddd7776e7ecd5c2eb226e08cf5ec70b398ae9b504341a84c21f1bf0 (5,481,306 bytes), selected exclusively by internal DEV-game validation. The derived set has 674 train images / 6,086 boxes and 260 validation images / 2,213 boxes; EVAL training frames: zero. Model provenance was recorded twice identically by scripts/record_trained_model.py. Completed validation label/prediction sheets were inspected; misses and small background false positives remain. Full frozen DEV comparison is running before candidate EVAL.

- Round-3 DEV integration check: the fixed first DEV clip at 1280-pixel inference gave precision 0.7300306599967726, recall 0.6177795985251946 and 158 ID switches, confirmed by two official metric runs. This was not a successful integration: the native training size is 640 and misses/fragmentation remain. Stop scheduling the 1280 DEV sweep, let its current clip finish, retain all artifacts, and compare 640/1280 on 100 fixed DEV frames at the unchanged 0.25 confidence before choosing the round-3 EVAL configuration. No fine-tuned model has touched EVAL. The raw 1280 sweep is partial and must not be reported as a complete cohort.

- Native-resolution probe confirmed twice on 100 fixed DEV frames (25 from one fixed clip per DEV game): 640-pixel inference gave precision 0.948051948051948, recall 0.8982102908277405, F1 0.922458357265939; 1280 gave precision 0.8784722222222222, recall 0.8489932885906041, F1 0.8634812286689421. Choose the native 640 training resolution for the round-3 full DEV/EVAL candidate. The 0.25 score threshold is unchanged. This small, partly in-training-game sample is a DEV integration diagnostic, not an EVAL result. Archive and report the unsuccessful 1280 attempt rather than mixing it into the new cohort.
- Code audit found ByteTrack was denied the existing low-confidence person observations, and the ten-player cap was applied before association. Prepare a fourth-round integration repair: preserve a separate association stream at the already-used 0.12 inference floor, retain primary detection evaluation at 0.25, and cap the final output after tracking. Official tracking metrics must score every output, including low-score matches. No threshold was selected using EVAL. A regression test fails on frozen round-3 code because real weak observations are discarded and replaced by interpolation; the repaired suite is being verified.

- Frozen round2/3/4 runtime source is now replayable from the original baseline using research/experiments/*.patch. scripts/export_experiments.py applied each patch to a fresh baseline copy and verified exact bytes; two exports matched. These contain code/licenses only, no frames, annotations or weights. The new ByteTrack regression test fails on frozen round3 and all 63 current tests pass after the repair. The round4 candidate remains unaccepted pending DEV and EVAL gates.

- Round2 complete EVAL is confirmed twice; reject as a standalone fix. Precision 0.31386389620718796→0.5532532303064528, recall 0.7286462494451842→0.878393253439858, HOTA 26.128372794972893→32.456694153664664, MOTA 29.151353750554815→53.252552152685304, IDF1 26.529491714596894→30.718111920605278, but ID switches 1087→1209 violate the fixed no-regression rule. Court acceptance falls 95.5160744500846%→9.534686971235194%, inverse-horizon violations 9033→0. This is not accepted standalone software. The already-frozen player/association integration candidates are measured as complete coupled candidates against the original incumbent; do not attribute their eventual gains to the court change alone.

- Fixed an evaluation-orchestration race: the DEV metric watcher read a per-clip status file while the corpus runner had created but not finished writing it, then exited with JSONDecodeError. Preserve the failed log, atomically replace future status files, and tolerate up to two transient parse failures while waiting. Restart read-only metric watchers; do not change predictions or cohort membership. This repairs measurement reliability, not model performance, and does not consume a vision-fix round.

- Round3 native-640 complete EVAL passed every declared gate and its court/team visual evidence was opened and reviewed. Accept as a coupled research pipeline: precision 95.95261784527587%, recall 90.74656014203285%, HOTA 44.53181561918667, MOTA 88.45272969374169, IDF1 45.28794373008023, ID switches 824. Court acceptance remains 9.534686971235194%, with no independent accuracy label. Fixed-crop end-to-end team accuracy is 37/49; conditional matched-only accuracy is lower than baseline on a larger, different matched subset and is disclosed, not called an across-the-board classifier improvement. Set stock defaults to these exact trained player bytes at 640, a separate pinned COCO ball model, anonymous Team A/B names, and automatic model acquisition. Court-only round2 remains rejected. Fourth-trial code/test stays isolated until its gate completes.

- Reject round4 and retain accepted round3. Complete EVAL reruns agree: detection precision/recall are identical, but HOTA 44.53181561918667→44.43158294468276, MOTA 88.45272969374169→88.3249001331558, IDF1 45.28794373008023→44.975555768975724, ID switches 824→857, fixed-crop correct teams 37/49→35/49. Small DEV gains did not generalize. The proposed weak-observation association policy is a rejected hypothesis, not a shipped improvement. Its runtime source patch and experiment-only regression test remain under research/experiments; the default runtime is restored to round3. No fifth vision-fix round or EVAL threshold tuning.

- Selected-version downstream and broader EVAL completed: 15 scored clips produce two unvalidated possession hypotheses, zero complete five-role tensors, and zero clusters. Eighteen additional EVAL clips (four other games, 12,478 frames) complete successfully but accept no court frames. Report 0% calibration coverage explicitly; do not turn successful process exits into a generalization-accuracy claim.
- Stock-config CPU MP4, auto-device MOV, no-main-view graceful failure and all-ten-stage cache reuse checks pass on a short real DEV excerpt plus a synthetic negative. This is an interface/container check, not a new-game accuracy benchmark; CUDA hardware is unavailable. Two summaries match. The final 0.2.0 wheel byte-matches all 24 runtime Python files and contains the required core/vendor licenses, no weights or footage.
- Final report and 196-word LinkedIn post are generated twice identically from confirmed artifacts. Demo selection is EVAL-only, disjoint, at most eight seconds per source interval and restricted to accepted calibration with actual valid player positions. On-screen DRAFT/approximation/selection notices and the extra-18-clips zero-coverage result prevent cherry-picked images from standing in for average performance.

- Media accepted after native video review and two identical full-decode/provenance checks: 62.06666666666667 s, 1920×1080 H.264 at 30 fps, 10 disjoint EVAL segments (maximum eight seconds each), 878 accepted source frames. LinkedIn and DRAFT copies are byte-identical, SHA-256 0f4074ed138ab713847c25072afc2a1e64b6d24211fc1ad5825c71a36d8e2043. The closing card explicitly includes zero coverage on the extra 18 clips. No LinkedIn upload/post is performed.

- Public release completed at https://github.com/mahin1-coder/PlaybookVision. The initial source HEAD 293c6f4ef1a4fe8612c2a929ccdaae4cea3abfe7 passed the fresh Linux CPU test-and-wheel workflow; model-release API digests match local assets. A login-free empty cache acquired all three default models and two integrity passes matched. Publication verification was recorded twice identically. The legacy origin push URL is disabled, the existing login state was preserved, and no Git history was rewritten. Final verification documents are a normal follow-up commit.

- User requested match footage only and results in the post. The new linkedin_matches.mp4 is a separate 48-second unannotated EVAL reel; the prior technical DRAFT remains intact. No analysis metrics, thresholds, model weights or original source videos changed. No source-calibration claim applies to unannotated source frames. Keep a small attribution line, with complete source credit in the post. Two complete format/hash/frame-count checks matched.
- The user identified an incorrect inherited co-author credit and requested its removal. Correct the current historical handoff wording and prepare a narrowly scoped metadata repair; do not assign credit based merely on an old trailer. Existing instructions forbid history rewrites, so any required exception must be explicit before applying it.

- User clarified that the video must show the model working on match footage, without presentation slides. Deliver linkedin_model.mp4: actual saved round3-native-eval predictions, large broadcast boxes/IDs and a small live court panel. Selected accepted intervals are interleaved with two explicitly unavailable-calibration tracking examples. No model parameters, metrics, source frames or identities are altered; no real-time inference-speed claim. The corrected 198-word post is job-focused and retains the full measured limitations. Keep both prior video versions separately.

- GitHub presentation refresh: use an original SVG banner with a clearly labeled illustrative court, a compact CI/Python/license badge row, the published actual-model demo link, navigable setup/evaluation sections, contributor guidance and issue forms. Preserve the real low court-coverage results and the unverified-playbook boundary. No broadcast frames or video are added to Git.
- Documentation audit found stale manual-first instructions, CPU-only auto selection, COCO/1280 player defaults, and a classical configuration mislabeled as the default. Correct the guide; preserve that exact historical YAML as classical_baseline.yaml and make default.yaml resolve identically to the current built-in automatic defaults. This aligns a documented preset; it does not alter runtime defaults, model weights, thresholds or any recorded experiment.

- Current media documentation now links the successfully published model-demo post at https://www.linkedin.com/feed/update/urn:li:activity:7537383063220072448/ and preserves its exact user-approved caption (hiring line at the end). Historical evaluation reports remain immutable; their earlier “not posted” statements describe their original checkpoint, not current delivery status.

- Repository About text now describes the actual Python tracking/projection scope; homepage links the published model demo. Topic tags reflect the implemented stack and task. These settings were updated through the existing owner GitHub CLI credentials because the connector does not expose repository-settings edits. No login state, release assets or Git history changed.
