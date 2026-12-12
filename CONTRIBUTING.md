# Contributing to PlaybookVision

Useful contributions improve reproducibility, identity continuity or court coverage while keeping failures visible. Start with an issue describing the problem or proposed change.

## Local setup

Use Python 3.11 and a separate branch:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
python -m pytest -q
```

The [README](README.md) covers model downloads and devices. Official metric-integration tests additionally use the pinned TrackEval checkout described in [REAL_EVALUATION.md](docs/REAL_EVALUATION.md).

## Reporting a problem

Include the exact command, Python/OS/device, effective configuration, video metadata and the error or incorrect behavior. `court_status.json` and a small diagnostic excerpt are usually more useful than a full run directory. Keep weights, source footage and large artifacts out of Git. Only share material you have permission to redistribute.

## Changes and pull requests

- Describe the concrete behavior change and how you checked it.
- Keep model choices and thresholds on DEV. Group evaluation splits by game, not neighboring clips.
- Report the full declared evaluation cohort, including missing or failed predictions. Show regressions and rejected attempts.
- Treat court acceptance as coverage, not accuracy. Never manufacture court labels from the model's own estimates.
- For code changes, run the existing tests and relevant checks. Use a focused regression test when it catches a real failure; prose-only changes do not need new tests.
- Keep generated frames, videos, checkpoints and parquet files outside the repository. Small aggregate evidence is welcome.

Preserve the existing core and third-party license notices. A short trajectory-clustering smoke test is not evidence of a team's real playbook.
