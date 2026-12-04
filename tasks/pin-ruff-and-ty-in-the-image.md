# Pin ruff and ty in the image so `make format` stops moving with Fedora

**Status:** proposed — needs go-ahead

**Priority:** 5

**Difficulty:** 3

**Created:** 2026-12-04 (William Emerison Six <billsix@gmail.com>)

**Source:** step 3 of `tasks/archive/2026/12/04/fix-red-format-baseline.md`.

## BLUF

`make format` went red on unchanged code because the gate's tools are unpinned: ty comes
from dnf (`entrypoint/01-install-base.sh`), and ruff comes from dnf and again from the
unpinned `dev` extra in `pyproject.toml` (the venv copy wins: `/venv/bin/ruff`). Pin
both. Done means the image installs fixed versions of ruff and ty and `make format`
passes on a fresh `make image`.

## Context

- Versions in the image on 2026-12-04: ruff 0.17.5 (`/venv/bin/ruff`), ty 0.0.99
  (`/usr/bin/ty`).
- The house rule for Python in an image (runClaudeInContainer
  `tasks/reference/python-coding-standard.md`, "Pin direct dependencies"): install every
  Python package into `/venv` with `pip install --force-reinstall`, pinned in a
  `constraints.txt` that `make update-pins` regenerates.
- This repo has no `constraints.txt` and no `update-pins` target yet;
  github.com/billsix/geometricalgebra has both (its ty and ruff were pinned on
  2026-12-01) and is the model to copy.

## Plan

1. Add `constraints.txt` and `make update-pins` as in geometricalgebra; install ruff and
   ty into `/venv` from it, and drop them from the dnf list.
2. `make image`, then `make format` must pass with no changes.

## Open questions

None.
