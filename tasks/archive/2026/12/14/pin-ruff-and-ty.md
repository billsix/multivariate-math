# The image's Python packages are pinned (done 2026-12-14)

The format gate's `ruff` and `ty` came from dnf, so each image rebuild could bring a
newer version and new findings with no change in this repository. Decision (William
Emerison Six <billsix@gmail.com>, 2026-12-14): pin the whole resolved Python set, as
github.com/billsix/geometricalgebra does. This also did
`tasks/pin-ruff-and-ty-in-the-image.md`, proposed on master on 2026-12-04 as step 3 of
`tasks/archive/2026/12/04/fix-red-format-baseline.md`; it was removed at the merge
(2026-12-15).

## What changed

- `constraints.txt` (new, 124 packages, among them ruff 0.17.7 and ty 1.4.0) is a
  `pip freeze` of a clean venv holding `pyproject.toml`'s dependencies and the
  `dev`/`notebooks`/`jupyter` extras. `make update-pins` regenerates it with the
  existing image (needs the network); then `make image` and the format gate.
- `entrypoint/pyproject_requirements.py` (copied from geometricalgebra) prints those
  lists as a requirements file, so the Dockerfile installs the dependencies with
  `pip install --force-reinstall -c constraints.txt`, then the package with `--no-deps`.
  `ty` joined the `dev` extra; `ruff` and `ty` left the dnf list in
  `entrypoint/01-install-base.sh`.
- `--force-reinstall` puts PyPI's PyOpenGL (4.0.0) in the venv, without Fedora's patch
  that picks EGL under Wayland. The Makefile's Wayland flags already set
  `PYOPENGL_PLATFORM=egl`; its comment now says the variable is required. This reverses
  the 2026-07-08 choice of dnf's PyOpenGL
  (`tasks/archive/2026/07/08/debian-to-fedora44-gacalc-model.md`). That choice answered
  a crash at `import OpenGL.GL` with no EGL library in the image; the image has
  `mesa-libEGL` now.
- With the pinned ty 1.4.0 and PyPI's PyOpenGL, the `ty: ignore[unsupported-operator]`
  on `glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)` was unused and was removed.

**Caveat:** Fedora's `OpenGL_accelerate` 3.1.10 is still on the system path, and PyPI
has no PyOpenGL-accelerate 4.0.0 wheel for the image's Python 3.15. PyOpenGL 4.0 checks
the version, finds it too old and turns accelerate off
(`OpenGL.acceleratesupport.ACCELERATE_AVAILABLE` is `False`), so GL calls take the
pure-Python path: correct, possibly slower.

## Checks

- `make image` built; every package in the venv matches its pin.
- `entrypoint/format.sh` in that image: exit 0, twice; the second run left 26 files
  unchanged.
- In that image, under Wayland with `PYOPENGL_PLATFORM=egl`: the crossproduct demo ran
  its main loop for 15 s with no error (stopped by `timeout`); the galgebra notebook and
  `src/plotting/plotting.py` exit 0.
