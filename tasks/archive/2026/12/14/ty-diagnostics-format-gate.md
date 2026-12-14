# The format gate was red; it passes now (done 2026-12-14)

`entrypoint/format.sh` had failed since 2026-07-29, when it began propagating every
step's failure. On 2026-12-14 it reported 99 `ty` diagnostics and 20 `ruff check`
errors that `--fix` cannot repair. The maintainer's go-ahead (William Emerison Six
<billsix@gmail.com>, 2026-12-14) was to fix them by discretion. `format.sh` now exits 0
on a clean checkout, and a second run changes nothing.

Tools: ruff 0.17.7 and ty 1.2.0, both from dnf (`entrypoint/01-install-base.sh`) and
unpinned. With this project's minimal `[tool.ruff]` config, that ruff enables several
hundred rules, so a newer dnf package can redden the gate with no change here; pinning is
proposed in `tasks/archive/2026/12/14/pin-ruff-and-ty.md`.

## What the 119 were, and the fix for each

- 45 `ty` diagnostics were in `src/crossproduct/crossproduct_old.py`, an untracked local
  file that a clean checkout does not have. Left alone; it was moved aside during the
  gate runs so that ruff would not rewrite it.
- 35 `invalid-type-form`: the `Globals` dataclass annotated its fields `any`; they are
  `Any` now. A second `use_ortho` field line was dropped.
- 4 attributes set but never declared: `Globals.vec3_after_rotate` and
  `Vector.translate_amount` are now declared, with defaults (`None`, `0.0`), so no
  constructor call changed.
- `pyMatrixStack.py`: the three stacks are annotated `list[np.ndarray]`. Inferred as
  `list[np.matrix]`, they rejected the `np.copy` results pushed onto them.
- `handle_inputs` returns `tuple[float, float] | None`, not `None`.
- `renderer.compile_shader`: `geom` is `str | None`, and the return type is
  `Generator[ShaderProgram]` (`Iterator` on a `@contextmanager` is deprecated).
- The galgebra notebook (`src/geometric-algebra/crossproduct.py`) imports `display` from
  `IPython.display` and attaches `project`/`reject`/`rotate` to the imported `Mv`
  rather than through `galgebra.mv`, which `import galgebra` does not load.
- `glfw.window_hint(..., GL_TRUE)` became `glfw.TRUE`.
- Two suppressions, each with its reason at the site, where the library's own annotation
  is what is wrong: `glfw.set_window_monitor(window, None, ...)` (NULL means windowed
  mode in GLFW) and `GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT` (PyOpenGL's constants
  are `int` subclasses at run time).
- Ruff, per case: `global g` removed where `g` is never rebound (4); two nested `if`s
  merged; an unused `glGetUniformLocation` result removed; `dict(...)` became a literal;
  `setup.py` lost a shebang it never used (the file is not executable).
  `_labels.py`'s `texExpToPng` call catches `(OSError, subprocess.CalledProcessError)`
  instead of `Exception`. The shutdown cleanup keeps its broad `except`, with
  `# noqa: BLE001, S110` and the reason, since any GL error there is moot.
  `B018` is ignored for `src/geometric-algebra/*.py` in `pyproject.toml`: in a jupytext
  notebook, a cell's last bare expression is the cell's output.

## Checks

- `format.sh` in the project image: exit 0, twice; the second run left 25 files
  unchanged.
- The crossproduct demo ran its main loop for 15 s with no traceback (stopped by
  `timeout`). The steps reached only by pressing "advance" were not exercised; the
  change there only declares two attributes.
- The galgebra notebook and `src/plotting/plotting.py` both ran to exit 0
  (`MPLBACKEND=Agg`).
- The 2026-07-29 note about reordered imports in `crossproduct.py` is settled: the
  `_labels` import sits in the sorted block, and the demo runs.
