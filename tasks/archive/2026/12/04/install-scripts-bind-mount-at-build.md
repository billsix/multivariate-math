# Bind-mount build-only install scripts into their RUN instead of COPYing them

**Created:** 2026-11-26 (William Emerison Six <billsix@gmail.com>). **Done:**
2026-12-04, overnight batch, branch `overnight-2026-12-04`.

**Source:** github.com/billsix/runClaudeInContainer
`tasks/reference/build-time-bind-mounts-for-install-scripts.md` (the rule and its
measurements)

## What was done

A build-only script (or input file) that a `COPY` put in the image is now a
`RUN --mount=type=bind` on the `RUN` that uses it, so the image no longer keeps it and
the layer's cache keys on the file. Converted with
github.com/billsix/runClaudeInContainer `tools/convert_install_copy_to_bind_mount.py`
where its forms fit, by hand otherwise, then read line by line.

- **Converted (by hand):** the one `COPY` of six files became mounts.
  `01-install-base.sh`, `02-install-emacs.sh` and `03-install-spyder.sh` are mounted
  into the package-install `RUN`, with `install-basedpyright.sh` and
  `basedpyright-requirements.txt` beside them, because `02-install-emacs.sh` runs that
  sibling script, which reads the requirements file. `04-install-notebook-tex.sh` is
  mounted into its own `RUN`. The comment above the `RUN` says so.

## Check

`make image` built with the default flags, and again with `USE_EMACS=1`, which ran
`install-basedpyright.sh` from its mount (it installed basedpyright 1.40.2).
`make format` against the image left the tree unchanged. `USE_SPYDER` stayed off, so
`03-install-spyder.sh`'s mount is unexercised.
