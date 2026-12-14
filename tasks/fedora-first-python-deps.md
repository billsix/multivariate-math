# Take the Python packages Fedora ships from Fedora; pin only the rest

**Status:** in progress (branch `fedora-first-python-deps`)

**Priority:** 3

**Difficulty:** 3

**Created:** 2026-12-14 (William Emerison Six <billsix@gmail.com>)

## BLUF

The image force-reinstalls every Python package from PyPI, pinned in `constraints.txt`
(`tasks/archive/2026/12/14/pin-ruff-and-ty.md`). That goes against the fleet decision
in github.com/billsix/runClaudeInContainer `tasks/decide-system-packages-per-project.md`
(William Emerison Six <billsix@gmail.com>, 2026-12-02): take a package from Fedora when
Fedora's works, PyPI only when it does not. Done means numpy, sympy, matplotlib, pillow
and PyOpenGL come from the dnf `python3-*` packages again, `constraints.txt` pins only
what pip installs into `/venv` (ruff and ty among them), and the image, the format gate
and the demos pass.

## Context

- `entrypoint/01-install-base.sh` installs the Fedora packages; the venv is
  `--system-site-packages`, so pip counts them as installed when no constraint asks for
  another version.
- `Dockerfile`'s pip step and the Makefile's `update-pins` target are the two places
  to change. Without `--force-reinstall`, pip installs into `/venv` only what Fedora
  lacks, and `pip freeze --local` lists exactly that.
- Fedora's `python3-pyopengl` selects EGL under Wayland by itself, so the Makefile's
  `PYOPENGL_PLATFORM=egl` goes back to being redundant.

## Decisions

- The maintainer agreed with the recommendation to rework the pinning this way
  (William Emerison Six <billsix@gmail.com>, 2026-12-14).
