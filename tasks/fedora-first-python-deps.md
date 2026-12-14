# Take the Python packages Fedora ships from Fedora; pin only the rest

**Created:** 2026-12-14 (William Emerison Six <billsix@gmail.com>). **Done:** 2026-12-14.

The image had force-reinstalled every Python package from PyPI, pinned in
`constraints.txt` (`tasks/archive/2026/12/14/pin-ruff-and-ty.md`), which went against
the fleet decision in github.com/billsix/runClaudeInContainer
`tasks/decide-system-packages-per-project.md` (William Emerison Six
<billsix@gmail.com>, 2026-12-02): a package comes from Fedora when Fedora's works, from
PyPI only when it does not. The maintainer agreed to rework it that way (William
Emerison Six <billsix@gmail.com>, 2026-12-14).

## What changed

- The `Dockerfile` pip step dropped `--force-reinstall`. pip counts the dnf
  `python3-*` packages (numpy, sympy with its mpmath, matplotlib, pillow, PyOpenGL)
  as installed through `--system-site-packages` and installs only the rest into `/venv`.
- `make update-pins` freezes a fresh `--system-site-packages` venv with
  `pip freeze --local`, so `constraints.txt` lists only the venv's own packages: 103
  pins, down from 124. The 21 that left are the Fedora-provided packages and their
  dependencies; every remaining pin kept its version, ruff 0.17.7 and ty 1.4.0 among
  them.
- The Makefile's comment on `PYOPENGL_PLATFORM=egl` says again that Fedora's patched
  PyOpenGL makes it redundant.
- Fedora's PyOpenGL 3.1.10 types the GL bit constants as `Constant` with no `|`, so the
  `glClear` call in `src/crossproduct/crossproduct.py` has its `ty: ignore` back.

## Verified

- `make image`; numpy 2.5.5, sympy 1.14.0, mpmath 1.4.1, matplotlib 3.11.2, pillow
  12.3.0 and PyOpenGL 3.1.10 import from `/usr/lib*`, galgebra, glfw and imgui-bundle
  from `/venv`; every pin matches; `pip check` clean; `/venv/bin` has ruff, ty,
  jupyter and jupytext; `OpenGL_accelerate` is on (it was off with PyPI's PyOpenGL 4.0).
- The format gate (`entrypoint/format.sh`) passes on the tracked tree (run in a clean
  worktree, since the untracked `src/crossproduct/crossproduct_old.py` has 49 findings
  of its own).
- The crossproduct demo ran 15 s under Xvfb and under Wayland with
  `PYOPENGL_PLATFORM` unset; the galgebra notebook and the plotting script exit 0.
- Trade-off accepted with the decision: the Fedora-provided packages are unpinned and
  move with `dnf upgrade`.
