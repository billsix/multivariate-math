# Apply the naming and scope rules, per language (bash, Python)

**Completed:** 2026-12-23 (William Emerison Six <billsix@gmail.com>), by the agent in an
overnight batch, on branch `naming-and-scope-2026-12-23`. Created 2026-11-25.

**Source:** github.com/billsix/towersofhanoi
`tasks/apply-naming-and-scope-rules-per-language-across-repositories.md` (the fleet task
that wrote this one).

## The rules

Five naming and scope rules, written per language in the coding standards of
github.com/billsix/runClaudeInContainer `tasks/reference/`: inline a binding used once;
a binding used twice does not automatically earn a name; declare at the point of use;
nest a one-caller helper in its caller (in C, a `static` function directly above it; not
in bash); shadow deliberately where the language allows it.

## Outcome

No change.

- **bash:** the survey (`survey_names_and_scope.py --language bash`) returned no leads
  for the scripts in `entrypoint/`.
- **Python:** swept on 2026-11-25
  (`tasks/archive/2026/11/25/apply-2026-11-06-naming-and-scope-rules.md`). A second
  survey found no helper to nest. The single-use locals it listed are the ones that
  sweep kept (the uniform locations in `renderer.py`, `stride`, the saved `sw`, the
  derivation's `b_doubleprime_2`), plus two of the same kind: `gs` in `renderer.py`'s
  `compile_shader` and `pyproject` in `entrypoint/pyproject_requirements.py`, each read
  from a file inside the `with` that opens it.

Out of scope: `src/crossproduct/pyMatrixStack.py`, a copy of
github.com/billsix/pyMatrixStack.

## Verification

None needed: no code changed.
