# SportsMOT source-check verification

The source checker was executed twice. A subsequent comparison of the saved JSON records asserted that the repositories, HTTP outcomes/errors, and skipped-official-source outcomes agree.

- Checker: `scripts/check_sportsmot_sources.py`.
- Records: `/Volumes/Untitled/playbookvision-data/sportsmot/acquisition-check-1.json` and `acquisition-check-2.json`.
- Integrity: `/Volumes/Untitled/playbookvision-data/sportsmot/metadata.SHA256SUMS` hashes those two metadata records. It is not a manifest of acquired footage.
- Dataset payload acquired by this attempt: 0 files, 0 bytes.
- New source-guard regression checks: **8 passed**, confirmed in two completed test invocations. Cases cover ordered source selection, stopping at the first usable category map, refusing official-source access without an existing login, and rejecting invalid/duplicate split identifiers.
- The full pre-existing CV regression suite was attempted but did not complete: the process blocked on local file reads before reporting results. It was terminated; no claim that the full suite currently passes is made. No pipeline/threshold source was modified and no CV fix was accepted.
- A Git whitespace-diff verification also blocked while mapping a loose Git object and was terminated. New checker/test files were already Ruff-checked and formatted. Neither blocked command produced a test assertion or a completed Git diff.

Bounded process samples were saved to the external drive as `sportsmot/pytest-stall-sample.txt` and `sportsmot/git-stall-sample.txt`. Earlier default pytest startups were observed waiting in pytest cache JSON loading. No cache or Git object was deleted to hide the condition.

No baseline, game split, real metric, court annotation, or media export was started after the source gate failed.
