# Media delivery and verification

## Current model-output demo

Current video: `/Volumes/Untitled/playbookvision-data/runs/real-01/linkedin_model.mp4`. It shows actual saved player boxes/IDs over the broadcast and matching court positions/trails when calibration is accepted. Two held-out tracking-only intervals explicitly show calibration unavailable; no coordinates are invented. It is recorded model output at source-video speed, not a claim about inference speed.

Format: 1920 × 1080, H.264, 30 fps, 45.067 seconds. No title cards, statistics slides, narration or added audio. Footage attribution and a small DRAFT marker remain visible. Two complete decode/integrity checks matched. SHA-256: `5f6e1bc48b66624705e17715a47ffe692adb48044030b3310638be2a3e27371d`. See linkedin-model-verification.json.

LINKEDIN_POST.md contains the approved caption published with the actual model output and unchanged EVAL results/limitations. Court intervals are selected for illustration; the video does not imply average calibration coverage. Published model demo and approved caption: https://www.linkedin.com/feed/update/urn:li:activity:7537383063220072448/.

## Previous match-only edit

The earlier match-only edit is `/Volumes/Untitled/playbookvision-data/runs/real-01/linkedin_matches.mp4`: 48 seconds of real, unannotated match footage from three EVAL games. It has no title cards, statistics slides, tracking boxes, court panel, synthetic scenes or added audio. Only the required SportsMOT attribution is overlaid. Each of the six source intervals is eight seconds. Two full-decode/integrity passes matched. See linkedin-matches-verification.json.

LINKEDIN_POST.md contains the results and limitations, ready to paste. This raw-footage edit does not visually demonstrate pipeline predictions. The technical DRAFT below is retained separately.

## Original technical DRAFT

LinkedIn video: `/Volumes/Untitled/playbookvision-data/runs/real-01/linkedin.mp4`.
Draft demo: `/Volumes/Untitled/playbookvision-data/runs/real-01/demo_DRAFT.mp4` (byte-identical research showcase).
Ready-to-paste text: LINKEDIN_POST.md. The later model-output edit is now published: https://www.linkedin.com/feed/update/urn:li:activity:7537383063220072448/.

Format: 1920 × 1080, H.264, 30 fps, 62.067 seconds, no audio.
Size: 16207599 bytes. SHA-256: `0f4074ed138ab713847c25072afc2a1e64b6d24211fc1ad5825c71a36d8e2043`.
Both verification passes fully decoded 1862 frames. The manifest checks 10 disjoint EVAL intervals, each at most 8 seconds, and 878 accepted source frames.

The requested opening, exact report headlines and SportsMOT credit are checked against the saved manifest. Native video inspection also reviewed all overview pages, a denser movement window and the readable closing card. See linkedin-visual-review.json for visible failures. The selected footage does not represent average court coverage.

No SportsMOT source frames, GT files, or video are redistributed in Git. Aggregate evaluation JSON and the small verification records are included so report numbers remain inspectable. Full heavy evidence and the 200-frame unlabeled DEV annotation pool remain external.
