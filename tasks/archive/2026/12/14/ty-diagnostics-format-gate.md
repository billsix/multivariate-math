# The format gate was red; it passes now (done 2026-12-14)

`entrypoint/format.sh` had failed since 2026-07-29, when it began propagating every
step's failure. Two branches fixed the same findings independently:

- master, on 2026-12-04: `tasks/archive/2026/12/04/fix-red-format-baseline.md` (54 `ty`
  diagnostics, 20 `ruff check` errors).
- `fedora-first-python-deps`, on 2026-12-14, cut from a master that predated that fix and
  so still had this task open. It found 99 `ty` diagnostics and 20 ruff errors; 45 of
  the `ty` ones were in the untracked local `src/crossproduct/crossproduct_old.py`.

At the merge (2026-12-15) the source kept master's fixes, which came first and had
since been through the trailing-comma and shadowing-rule passes. The branch's
differed only in style:

- it caught `(OSError, subprocess.CalledProcessError)` around `texExpToPng` instead of a
  `noqa`'d `Exception`;
- it typed `compile_shader`'s `geom` as `str | None`.

The 2026-07-29 note about reordered imports in `crossproduct.py` is settled. The
`_labels` import sits in the sorted block, and the crossproduct demo runs.
