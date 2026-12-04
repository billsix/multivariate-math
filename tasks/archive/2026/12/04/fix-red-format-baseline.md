# `make format` is red on master: 20 ruff errors and 54 ty diagnostics

**Done:** 2026-12-04, overnight batch, branch `overnight-2026-12-04` (go-ahead: William
Emerison Six <billsix@gmail.com>, 2026-12-04).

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

## What was done

- **Autofixes kept** (42 by ruff): import sorting, `typing.Iterator` →
  `collections.abc`, `import OpenGL.GL.shaders as shaders` →
  `from OpenGL.GL import shaders`, `float(0.0)` → `0.0`,
  `import matplotlib.animation as animation` → `from matplotlib import animation`, a
  blank line.
- **ruff, by hand:**
  - B018 in the two Jupytext notebook folders (`src/geometric-algebra`, `src/plotting`)
    is ignored in `pyproject.toml` `[tool.ruff.lint.per-file-ignores]`: a bare
    expression ending a cell is how a notebook shows a value.
  - `display` is imported from `IPython.display` (it was used, never imported).
  - `setup.py`: shebang removed (EXE001; the file is not executable and is not run
    directly).
  - `_labels.py`: two deliberate catch-alls kept with `noqa` and the reason on the line
    above (a failed `texExpToPng` means no label; the GL context may be gone at
    shutdown).
  - `crossproduct.py`: four `global g` lines dropped (`g` is only mutated, never
    rebound), the duplicate `use_ortho` field removed from `Globals`, a nested `if`
    merged; `plotting.py`: `dict()` → literal, a nested `if` merged.
- **ty, by hand:** `any` → `typing.Any` in `Globals` (35); `Globals` gained
  `vec3_after_rotate` and `Vector` (`renderer.py`) gained
  `translate_amount: float = 0.0`, both attributes the code already set; `handle_inputs`
  is annotated `-> tuple[float, float] | None` (it returns the mouse position);
  `glfw.TRUE` replaces PyOpenGL's `GL_TRUE` in a GLFW call; `galgebra.mv.Mv.x = …` →
  `Mv.x = …`; `compile_shader` returns `Generator[ShaderProgram, None, None]`; the
  matrix stacks in `src/crossproduct/pyMatrixStack.py` are annotated `list[np.ndarray]`.
  Two stub gaps are suppressed with `ty: ignore` and the reason above the line: GLFW's
  `set_window_monitor(window, None, …)` (no monitor = windowed mode) and PyOpenGL's
  `GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT` (ints at runtime).
- The `compile_shader(..., None)` argument ty flagged went away with the image shader,
  deleted by `tasks/archive/2026/12/04/remove-vestigial-static-image-path.md`.
- **Checked:** `make format` (run through `make shell-exec`) exits 0, and a second run
  changes nothing; the two `src/geometric-algebra` notebooks and
  `src/plotting/plotting.py` run to exit 0 as scripts (`MPLBACKEND=Agg`); `renderer`,
  `_labels` and `pyMatrixStack` import. **Not run:** the crossproduct demo (needs a
  display), owed.
- `src/crossproduct/pyMatrixStack.py` is a copy of github.com/billsix/pyMatrixStack; the
  same three annotations may be wanted there.
- Pinning ruff and ty (old step 3) is its own task:
  `tasks/pin-ruff-and-ty-in-the-image.md`.
