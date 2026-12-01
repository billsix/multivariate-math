# Install the image's Python packages with pip, not uv

**Status:** in progress (go-ahead from William Emerison Six <billsix@gmail.com>, 2026-12-01)
**Priority:** 3
**Difficulty:** 1
**Part of:** github.com/billsix/runClaudeInContainer `tasks/replace-uv-with-pip-in-python-image-advice.md` (the decision and the new rule)

## BLUF

The dependency install in the `Dockerfile` is already pip. uv is left only in the editable
self-installs (`entrypoint/shell.sh`, `entrypoint/jupyter.sh`, the `format` recipe) and in
`entrypoint/01-install-base.sh`. Switch those to pip and drop the package. Done means no uv in the
build, and the image and `make format` pass.

## Context

- **A deliberate exception to the house rule stays.** runClaudeInContainer
  `tasks/reference/python-coding-standard.md` says every package goes into `/venv` with
  `pip install --force-reinstall`. This repo instead installs with plain pip so the dnf packages
  visible through `--system-site-packages` count as satisfied: Fedora's `python3-pyopengl` carries
  a patch that selects EGL under Wayland, which the GL demos need, and a venv copy from PyPI would
  shadow it. The switch keeps that; the follow-up runClaudeInContainer
  `tasks/decide-system-packages-per-project.md` is where such per-project choices get decided.
- The Dockerfile comments that contrast pip with uv are reworded to stand alone.
- No CI workflow and no `CLAUDE.md`.
