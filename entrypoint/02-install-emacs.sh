#!/usr/bin/env bash
#
# 02-install-emacs.sh -- Emacs + the basedpyright language server that
# lsp-pyright drives. Corresponds to the Dockerfile's USE_EMACS flag; the
# Dockerfile runs this only when USE_EMACS=1. No options -- see 01-install-base.sh.
#
# install-basedpyright.sh (copied beside this script) pip-installs basedpyright
# into its own venv with the Node.js it runs on, so there is no npm and it works
# offline, and links basedpyright-langserver into /usr/local/bin for lsp-pyright.
#
# Two commands, so accumulate their exit statuses.
set -uo pipefail
status=0

dnf install -y emacs || status=1
"$(dirname "$0")/install-basedpyright.sh" || status=1

exit $status
