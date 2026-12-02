# Install the image's Python packages with pip, not uv

**Archived:** 2026-12-01

**Part of:** github.com/billsix/runClaudeInContainer `tasks/archive/2026/12/01/replace-uv-with-pip-in-python-image-advice.md` (the decision and the new rule)

The image no longer uses uv. The editable self-installs (`entrypoint/shell.sh`,
`entrypoint/jupyter.sh`, the `format` recipe) are `pip install --quiet --no-deps --no-index
--no-build-isolation -e .`, `uv` left `entrypoint/01-install-base.sh`, and the image sets
`PIP_DISABLE_PIP_VERSION_CHECK=1`.

**A deliberate exception to the house rule stays.** The dependency install was already plain pip,
without `--force-reinstall`, so the dnf packages visible through `--system-site-packages` count as
satisfied. Fedora's `python3-pyopengl` carries the EGL-under-Wayland patch the GL demos need, and
a venv copy would shadow it. The `Dockerfile` comment now states this as an exception to
runClaudeInContainer `tasks/reference/python-coding-standard.md` rather than contrasting uv. Such
per-project choices are runClaudeInContainer `tasks/decide-system-packages-per-project.md`.

**Checked 2026-12-01 (nested):** `make image` exits 0. Through `make shell-exec`, `multivariatemath`
is installed editable from `/mvm`, and `import OpenGL` resolves to Fedora's
`/usr/lib/python3.15/site-packages/OpenGL`.

**`make format` was already red, before this change:** ruff reported 62 errors (42 autofixed, 20
left, five of them B018) and ty 54 diagnostics, 35 of them `invalid-type-form` for `any` used as a
type, in source this change does not touch. The formatter's rewrites of four `src/` files were
reverted, and the red baseline is its own task, `tasks/fix-red-format-baseline.md`. No CI workflow.
