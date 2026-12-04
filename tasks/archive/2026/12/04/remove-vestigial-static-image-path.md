# Remove the vestigial static-image texture path; fix the axis early-return

**Created:** 2026-08-27 (William Emerison Six <billsix@gmail.com>). **Done:**
2026-12-04, overnight batch, branch `overnight-2026-12-04`.

## Decision (William Emerison Six <billsix@gmail.com>, 2026-12-04)

(a) Delete the static-image path: `_labels.py` already degrades gracefully when
`texExpToPng` is absent, so no fallback is wanted.

## What was done

- Deleted `generate_texture` and `load_and_flip_image`
  (`src/crossproduct/crossproduct.py`), `do_draw_image`
  (`src/crossproduct/renderer.py`), the nine `src/crossproduct/images/*.png`, and the 16
  imports only they used (`PIL.ImageOps`, the texture GL names,
  `GL_ELEMENT_ARRAY_BUFFER`, `GL_FALSE`).
- Also deleted the `image.vert` / `image.frag` shader pair and its `compile_shader` call
  in `crossproduct.py` (bound as `image_shader`, used only by `do_draw_image`; found in
  a second pass). Each `compile_shader` binds its own empty VAO, which stays bound, so
  the frame loop now runs with the lines shader's VAO instead of the image shader's: the
  same empty state.
- `vertices_of_axis()`: the early return was inside a `for y in range(-10, 11)` loop
  whose body never used `y`, so it always returned after the first pass. One arrow is
  right (`do_draw_axis` rotates it onto each axis); the loop was removed and the
  vertices are unchanged.
- `tasks/reference/crossproduct-demo-architecture.md`: the "Dead / suspect code" and
  "Follow-on" sections became "Axis arrows".
- Checked: ruff (unused imports) and `ruff format` clean on the two files; `renderer`
  and `_labels` import in the project image. **Not run:** the demo itself (the image has
  no Xvfb, and the maintainer's display is needed); a run of `crossproduct.py` is owed.
- The rest of the red `make format` baseline is `tasks/fix-red-format-baseline.md`.
