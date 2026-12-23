.DEFAULT_GOAL := help

USE_SPYDER ?= 0
# Emacs is in the image by default; `make image MINIMAL_IMAGE=1` leaves it out.
USE_EMACS ?= $(if $(filter 1,$(MINIMAL_IMAGE)),0,1)

CONTAINER_CMD ?= $(shell command -v podman >/dev/null 2>&1 && echo podman || echo docker)
CONTAINER_NAME = multivariate-math

# Extra flags for every container `run`. Auto-set when running nested inside a
# runClaudeInContainer/runCrushInContainer sandbox (which exports NESTED_PODMAN=1,
# making --cgroups=disabled apply so podman-in-podman works); empty — and
# byte-identical behavior — on a normal host. Overridable:
#   make shell PODMAN_RUN_FLAGS='--cgroups=disabled --network=host'
# On `run` lines only, never `build` (podman build rejects --cgroups). Convention:
# runClaudeInContainer tasks/reference/nested-podman-design.md.
# Only where the cgroup tree is read-only (an older host stack); elsewhere a nested run keeps
# its cgroup, so --memory, --cpus, --pids-limit and podman stats work.
PODMAN_RUN_FLAGS ?= $(if $(filter 1,$(NESTED_PODMAN)),$(if $(shell test -w /sys/fs/cgroup/cgroup.subtree_control || echo ro),--cgroups=disabled))

TMUX_FILE := $(HOME)/.tmux.conf
TMUX_REAL_PATH := $(shell readlink -f $(TMUX_FILE))
TMUX_MOUNT := $(shell if [ -f $(TMUX_REAL_PATH) ]; then echo "-v $(TMUX_REAL_PATH):/root/.tmux.conf:Z" ; fi)

GITCONFIG_FILE := $(HOME)/.gitconfig
GITCONFIG_REAL_PATH := $(shell readlink -f $(GITCONFIG_FILE))
GITCONFIG_MOUNT := $(shell if [ -f $(GITCONFIG_REAL_PATH) ]; then echo "-v $(GITCONFIG_REAL_PATH):/root/.gitconfig:Z" ; fi)



FILES_TO_MOUNT = -v $(shell pwd):/mvm/:Z \
		-v ./entrypoint/entrypoint.sh:/entrypoint.sh:Z \
		-v ./entrypoint/jupyter.sh:/usr/local/bin/jupyter.sh:Z \
		-v ./entrypoint/spyder.sh:/usr/local/bin/spyder.sh:Z \
		-v ./entrypoint/format.sh:/format.sh:Z \
		-v ./output/:/output/:Z \
                $(TMUX_MOUNT) \
                $(GITCONFIG_MOUNT)

EXPOSE_PORT = -p 8888:8888

X_FLAGS_FOR_CONTAINER = -e DISPLAY=$(DISPLAY) \
	-v /tmp/.X11-unix:/tmp/.X11-unix \
	--security-opt label=type:container_runtime_t

# GPU render node for hardware GL (Wayland EGL / X11); skipped if /dev/dri is absent.
DRI_DEVICE := $(shell [ -d /dev/dri ] && echo "--device /dev/dri")

# Wayland for the GUI demos, WITHOUT breaking imgui_bundle (same setup as mvp).
# The demos' `import glfw` (PyPI) loads first, then imgui_bundle's native lib --
# and BOTH bind the same soname `libglfw.so.3`.  PyPI glfw's *Wayland-only*
# build lacks `glfwGetX11Window` (which imgui_bundle needs), so forcing that
# variant crashes imgui_bundle.  Instead point PyPI glfw at the SYSTEM Fedora
# libglfw (a DUAL X11+Wayland build, from the `glfw` rpm); it loads first, so
# imgui_bundle binds the same dual lib and GLFW picks Wayland at runtime via
# WAYLAND_DISPLAY.
#
# PYOPENGL_PLATFORM=egl: under Wayland, GLFW creates an EGL context, and
# PyOpenGL's GLX default can't see it ("Attempt to retrieve context when no
# valid context").  Fedora's python3-pyopengl (which the image installs) is
# patched to select EGL automatically when XDG_SESSION_TYPE=wayland, so this
# variable is redundant here -- kept because it documents the requirement and
# covers a non-Fedora PyOpenGL sneaking into the venv.
#
# The host's Wayland socket, by itself, in a runtime directory of the container's own.  Never
# the host's whole XDG_RUNTIME_DIR: it also holds the ssh and gpg agents' sockets.  realpath
# follows WSL's link into /mnt/wslg, and is empty when there is no socket; programs then use X11.
CONTAINER_RUNTIME_DIR := /run/user/0
host_socket = $(if $(and $(XDG_RUNTIME_DIR),$(1)),$(realpath $(XDG_RUNTIME_DIR)/$(1)))
WAYLAND_SOCKET := $(call host_socket,$(WAYLAND_DISPLAY))
WAYLAND_FLAGS_FOR_CONTAINER = -e XDG_RUNTIME_DIR=$(CONTAINER_RUNTIME_DIR) \
	--tmpfs $(CONTAINER_RUNTIME_DIR):rw,mode=0700 \
	-e PYGLFW_LIBRARY=/usr/lib64/libglfw.so.3 \
	$(if $(WAYLAND_SOCKET),-e XDG_SESSION_TYPE=wayland -e PYOPENGL_PLATFORM=egl -e WAYLAND_DISPLAY=wayland-0 -v $(WAYLAND_SOCKET):$(CONTAINER_RUNTIME_DIR)/wayland-0) \
	$(DRI_DEVICE)

# USE_EMACS=1 (the default) bind-mounts the vendored host elpa tree into the
# container so `make shell` can *use* the vendored packages (:U chowns it to
# the container user, :z relabels for SELinux).  USE_EMACS=0 (or
# MINIMAL_IMAGE=1) mounts nothing.  MELPA is never contacted during a normal
# image build; to *refresh* the vendored packages, use
# `make update-emacs-packages` below.
ifeq ($(USE_EMACS), 1)
  ELPA_MOUNT= -v $(CURDIR)/entrypoint/dotfiles/.emacs.d/elpa:/root/.emacs.d/elpa:U,z
else
  ELPA_MOUNT=
endif


.PHONY: all
all: image shell ## Build the image and go into the shell

.PHONY: image
image: ## Build the OCI image
	$(CONTAINER_CMD) build -t $(CONTAINER_NAME) \
                         --build-arg USE_SPYDER=$(USE_SPYDER) \
                         --build-arg USE_EMACS=$(USE_EMACS) \
                         .

# Regenerate constraints.txt, the exact versions the image installs into /venv
# (pyproject.toml's dependencies + the dev/notebooks/jupyter extras, less what
# the dnf python3-* packages already provide), resolved for the image's own
# Python: installed into a fresh --system-site-packages venv, as the image's is,
# and frozen with --local, so only the venv's own packages are listed, minus pip
# itself. Uses the existing image; needs the network. Then `make image` and the
# format gate.
.PHONY: update-pins
update-pins: ## (container, network) re-resolve constraints.txt, the image's pinned Python versions
	$(CONTAINER_CMD) run $(PODMAN_RUN_FLAGS) --rm \
		-v $(CURDIR):/mvm:Z \
		--entrypoint /bin/bash \
		$(CONTAINER_NAME) \
		-c 'cd /mvm && \
			python3 entrypoint/pyproject_requirements.py dev notebooks jupyter > /tmp/requirements.txt && \
			python3 -m venv --system-site-packages /tmp/lock && \
			/tmp/lock/bin/pip install --quiet -r /tmp/requirements.txt setuptools wheel && \
			{ echo "# Generated by make update-pins (pip freeze --local of a fresh venv). Do not edit."; \
			  /tmp/lock/bin/pip freeze --local --all | grep -v "^pip=="; } > constraints.txt'

.PHONY: clean
clean: ## Delete the output directory, cleaning out the built PDFs
	rm -rf output/*

# --- shell / shell-exec share ONE container invocation, defined here so the two
# targets can never drift. Scoped to this pair ONLY. See runClaudeInContainer
# tasks/add-shell-exec-target.md for the design.
SHELL_RUN_FLAGS = \
		--entrypoint /bin/bash \
		$(FILES_TO_MOUNT) \
		-v ./entrypoint/shell.sh:/shell.sh:Z \
		$(X_FLAGS_FOR_CONTAINER) \
		$(WAYLAND_FLAGS_FOR_CONTAINER) \
		$(EXPOSE_PORT) \
		$(ELPA_MOUNT)

# In-container repo mount path (matches FILES_TO_MOUNT: -v $(pwd):/mvm/).
REPO_MOUNT = /mvm

# shell-exec payload: cd to the repo root (independent of shell.sh's own cd), then
# run the inline CMD, else the repo-relative SCRIPT. Prefers CMD when both are set.
SHELL_EXEC_ARGS = -c 'cd $(REPO_MOUNT) && $(if $(CMD),$(CMD),exec bash $(SCRIPT))'

.PHONY: shell
shell: ## Get Shell into a ephermeral container made from the image
	$(CONTAINER_CMD) run $(PODMAN_RUN_FLAGS) -it --rm $(SHELL_RUN_FLAGS) $(CONTAINER_NAME) /shell.sh

.PHONY: shell-exec
# First line of a target that runs in the image and must not build it: say what to run
# when the image is absent.
REQUIRE_IMAGE = @$(CONTAINER_CMD) image exists $(CONTAINER_NAME) || \
	{ echo "no '$(CONTAINER_NAME)' image: run 'make image' first"; exit 2; }

shell-exec: ## Run a script/command in the container env (no TTY): make shell-exec SCRIPT=path | CMD='...'
	$(if $(strip $(SCRIPT)$(CMD)),,$(error usage: make shell-exec SCRIPT=<repo-relative path> | CMD="..."))
	$(REQUIRE_IMAGE)
	$(CONTAINER_CMD) run $(PODMAN_RUN_FLAGS) --rm $(SHELL_RUN_FLAGS) $(CONTAINER_NAME) /shell.sh $(SHELL_EXEC_ARGS)

.PHONY: jupyter
jupyter: image ## Launch JupyterLab (mvm kernel) on http://127.0.0.1:8888/lab
	$(CONTAINER_CMD) run $(PODMAN_RUN_FLAGS) -it --rm \
		--entrypoint /bin/bash \
		$(FILES_TO_MOUNT) \
		$(X_FLAGS_FOR_CONTAINER) \
		$(WAYLAND_FLAGS_FOR_CONTAINER) \
		$(EXPOSE_PORT) \
		$(ELPA_MOUNT) \
		$(CONTAINER_NAME) \
		/usr/local/bin/jupyter.sh

# Run ruff + ty over the source INSIDE the container (the image's pinned
# toolchain).  The editable install overlays the image's baked-in copy of the
# package with the live bind-mounted tree first, so ty checks what's on disk.
.PHONY: format
format: image ## (container) ruff + ty over the source (entrypoint/format.sh)
	$(CONTAINER_CMD) run $(PODMAN_RUN_FLAGS) --rm \
		--entrypoint /bin/bash \
		$(FILES_TO_MOUNT) \
		$(CONTAINER_NAME) \
		-c 'set -e; source /venv/bin/activate; cd /mvm; \
		    pip install --quiet --no-deps --no-index --no-build-isolation -e .; \
		    bash /format.sh'
	$(MAKE) format-markdown

.PHONY: pdfs
pdfs: image ## (container) build the proofs (proofs/*.tex) into PDFs in ./output
	$(CONTAINER_CMD) run $(PODMAN_RUN_FLAGS) --rm \
		--entrypoint /bin/bash \
		$(FILES_TO_MOUNT) \
		-v ./entrypoint/pdfs.sh:/pdfs.sh:Z \
		$(CONTAINER_NAME) \
		/pdfs.sh

# Refresh the vendored Emacs packages. Forces USE_EMACS=1 and rebuilds the
# image first (so it doesn't matter whether the last `make image` set
# USE_EMACS). Then, in the container, wipes the elpa tree and reinstalls from
# MELPA into the host's bind-mounted entrypoint/dotfiles/.emacs.d/elpa (the
# current install-melpa-packages.el is mounted read-only, so edits to it take
# effect without a rebuild). Finally strips compiled *.elc/*.eln (regenerated,
# machine-specific build artifacts) and force-stages the whole tree (git add
# -A -f overrides .gitignore's *.elc/*.eln patterns) so the vendored tree is
# ready to commit. Needs network access.
.PHONY: update-emacs-packages
update-emacs-packages: ## USE_EMACS=1: rebuild image, wipe+reinstall elpa, strip *.elc/*.eln, git add -f
	$(MAKE) image USE_EMACS=1
	$(CONTAINER_CMD) run $(PODMAN_RUN_FLAGS) --rm \
		-v $(CURDIR)/entrypoint/dotfiles/.emacs.d/elpa:/root/.emacs.d/elpa:U,z \
		-v $(CURDIR)/entrypoint/dotfiles/.emacs.d/install-melpa-packages.el:/root/.emacs.d/install-melpa-packages.el:ro,z \
		--entrypoint /bin/bash \
		$(CONTAINER_NAME) \
		-c 'set -e; find /root/.emacs.d/elpa -mindepth 1 -delete; \
		    emacs --batch --load /root/.emacs.d/install-melpa-packages.el'
	cd $(CURDIR)/entrypoint/dotfiles/.emacs.d/elpa && \
		find . \( -iname '*.elc' -o -iname '*.eln' \) -delete && \
		git add -A -f .
	@echo "Done: reinstalled packages, stripped *.elc/*.eln, staged elpa -- review and commit."

.PHONY: image-export
image-export: ## export the OCI image to a timestamped tar in the repo root
	$(CONTAINER_CMD) save $(CONTAINER_NAME) -o $(CONTAINER_NAME)-$(shell date +%m-%d-%Y_%H-%M-%S).tar

.PHONY: image-import
image-import: ## import an OCI image tar: make image-import FILE=foo.tar
	$(CONTAINER_CMD) load -i $(FILE)

# Lists each target whose line carries a "## description" comment, such as
# "image: ## Build the image". The pattern matches a target name (letters, digits,
# "_", "-") and a colon, then "## " and the text; awk splits each match at
# ":...## " into the name and the description.
.PHONY: help
help:
	@grep --extended-regexp '^[a-zA-Z0-9_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-30s\033[0m %s\n", $$1, $$2}'

.PHONY: format-markdown
format-markdown: image ## Rewrap the repo's Markdown to 88 columns (mdformat in the image; .mdformat.toml)
	$(CONTAINER_CMD) run $(PODMAN_RUN_FLAGS) --rm --entrypoint /bin/bash \
		-v $(CURDIR):/markdown:z -w /markdown $(CONTAINER_NAME) \
		entrypoint/format-markdown.sh
