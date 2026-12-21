# Container template conformance: the shared mdformat files

**Status:** in progress (fleet check, William Emerison Six <billsix@gmail.com>,
2026-12-21: "go ahead with the fleet conformance check")

**Priority:** 5

**Difficulty:** 1

**Source:** github.com/billsix/runClaudeInContainer
`tasks/review/2026/12/21/fleet-template-conformance.md`, finding 2.

## BLUF

The shared mdformat files are the copies from before `.mdformat-exclude`: the excludes
are an `exclude` key in `.mdformat.toml`, which mdformat refuses below Python 3.13. Done
means the files match runClaudeInContainer's current copies.

## Open questions

None.
