# Container template conformance: the shared mdformat files

**Completed:** 2026-12-21, on branch `template-conformance-2026-12-21` (fleet check,
William Emerison Six <billsix@gmail.com>: "go ahead with the fleet conformance check").

**Source:** github.com/billsix/runClaudeInContainer
`tasks/review/2026/12/21/fleet-template-conformance.md`, finding 2.

## What was done

`format-markdown.sh` replaced with runClaudeInContainer's current copy
(`install-mdformat.sh` was already current); `.mdformat.toml` with the downstream
variant; its `exclude` key moved to a new `.mdformat-exclude` (`tasks/review/**`,
`**/elpa/**`). Done with that review's
`tasks/adhoc/fleet-template-conformance-check/update_mdformat_copies.py`.

## Verification

The new `format-markdown.sh`, run from the repository root with the pinned mdformat
(0.7.22, a venv from `mdformat-requirements.txt`), exits 0 and changes no file. The
image needs no rebuild: `install-mdformat.sh` did not change.
