# Python: wrapped calls stack one argument per line (trailing commas)

**Created:** 2026-12-04 (William Emerison Six <billsix@gmail.com>). **Done:**
2026-12-04, overnight batch, branch `overnight-2026-12-04`.

## What was done

The shared Python coding standard says a wrapped call, signature or display stacks its
items one per line, by a trailing comma after the last item
(github.com/billsix/runClaudeInContainer `tasks/reference/python-coding-standard.md`, "A
wrapped call stacks its arguments one per line"). The shared tool
`add_trailing_commas.py` (same repository, `tasks/reference/`) added the commas, and
`ruff format` stacked them.

- **Scope:** every tracked `.py` file of this repository's own (`src/`, `setup.py`),
  with `format.sh`'s `--line-length=88`. Left out: the vendored Emacs tree under
  `entrypoint/dotfiles/`.

- **Commits:** 6 commas in 2 files, then `ruff format` (`47346c6`). A second run of the
  tool added nothing. The format commits are in `.git-blame-ignore-revs`.

- **Gates:** `entrypoint/format.sh` (ruff check, ruff format, ty, mdformat) clean; the
  repository has no test suite.
