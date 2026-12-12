# Public release verification

Repository: https://github.com/mahin1-coder/PlaybookVision (public, default branch main).

Initial source commit: `293c6f4ef1a4fe8612c2a929ccdaae4cea3abfe7`. Its fresh Linux/Python 3.11 CPU test-and-wheel workflow passed: https://github.com/mahin1-coder/PlaybookVision/actions/runs/48928761361. The local regression suite also passed all 63 tests. Later verification/document commits descend normally from this source; no history was rewritten.

Immutable research model release: https://github.com/mahin1-coder/PlaybookVision/releases/tag/models-v1. Its uploaded asset sizes and SHA-256 digests match the local release files. All three stock models downloaded without a login into an empty external cache; a second integrity check matched exactly. See publication-checks.json and public-model-downloads.json. No account login state was changed.

The legacy CAV-camera origin push URL is disabled. Heavy footage, source annotations, models and videos remain external; the model checkpoint is a release asset rather than a Git blob. The iCloud checkout is retained as a backup. Nothing has been posted to LinkedIn.

The demo and post are indexed in MEDIA.md. The package is an explicitly limited research release: court coverage/generalization and real-playbook recognition remain unsolved, as detailed in FINAL_REPORT.md and the root NEEDS_HUMAN.md.
