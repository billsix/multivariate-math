# `make format` is red on master: 20 ruff errors and 54 ty diagnostics

**Status:** proposed — needs go-ahead

**Priority:** 4

**Difficulty:** 4

## BLUF

`make format` (ruff check --fix, ruff format, ty) exits non-zero on a clean master as of
2026-12-01, in source no recent change touched. Make it pass. Done means `make format`
exits 0 and changes nothing on a clean tree.

## Context

- Found while switching the image from uv to pip
  (`tasks/archive/2026/12/01/replace-uv-with-pip.md`), which did not cause it: the
  gate's ruff and ty come from dnf, unpinned, so a newer release of either can add
  diagnostics to unchanged code.
- **ruff:** 62 errors, 42 of them autofixed (rewriting `src/crossproduct/renderer.py`,
  `src/geometric-algebra/crossproduct.py`, `src/geometric-algebra/twod.py` and
  `src/plotting/plotting.py`), 20 left, five of them B018 (useless expression).
- **ty:** 54 diagnostics. 35 are `invalid-type-form` ("Function `any` is not valid in a
  type expression": `any` written where `typing.Any` was meant). The rest include
  `invalid-argument-type` (6), `missing-union-attribute` (3), `unresolved-reference` for
  `display` (2), `possibly-missing-submodule` for `mv` (3), and one each of
  `invalid-assignment`, `invalid-explicit-return`, `missing-attribute`,
  `unsupported-operator` and `deprecated`.
- To reproduce: `make format` on a clean checkout, then `git diff --stat` for the
  autofixes.

## Plan

1. Run `make format`, review the 42 autofixes, and keep them.
2. Fix the 20 remaining ruff errors and the ty diagnostics: `any` becomes `typing.Any`;
   each other one fixed or suppressed with a reason.
3. Consider pinning ruff and ty, so the gate stops moving with Fedora
   (runClaudeInContainer `tasks/reference/python-coding-standard.md`, "Pin direct
   dependencies").
