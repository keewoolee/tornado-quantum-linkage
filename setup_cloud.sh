#!/bin/bash
# One-time setup of a fresh Linux box, run from the repository directory:
#
#   ./setup_cloud.sh
#   tmux new -s tc
#   source env.sh && ./experiments90.sh all
#
# Debian/Ubuntu: installs tmux and python3-fpylll/numpy/matplotlib with apt.
# Otherwise, or with FORCE_MAMBA=1: a micromamba environment from conda-forge
# in $HOME/micromamba (MM to change). Writes env.sh (export PY=...) so that
# experiments90.sh uses the right Python, then runs the hash-model check.
set -eu
cd "$(dirname "$0")"
SUDO=""; [ "$(id -u)" -ne 0 ] && SUDO=sudo
MM=${MM:-$HOME/micromamba}
ok() { "$1" -c "import fpylll, numpy, matplotlib" >/dev/null 2>&1; }

PY=""
if [ -z "${FORCE_MAMBA:-}" ] && command -v apt-get >/dev/null; then
  if [ -n "$SUDO" ] && ! sudo -n true 2>/dev/null; then
    echo "== sudo needs your password for apt-get:"
    sudo -v
  fi
  echo "== apt: installing tmux, git, python3-fpylll, python3-numpy, python3-matplotlib (1-5 min)"
  $SUDO apt-get update
  $SUDO env DEBIAN_FRONTEND=noninteractive apt-get install -y \
      tmux git python3 python3-fpylll python3-numpy python3-matplotlib || true
  if ok python3; then PY=python3; echo "== apt: done"
  else echo "== apt: python3-fpylll not usable from apt, falling back to micromamba"; fi
fi
if [ -z "$PY" ]; then
  echo "== micromamba: creating environment tclink in $MM (a few minutes)"
  case "$(uname -s)-$(uname -m)" in
    Linux-x86_64) ARCH=linux-64 ;;  Linux-aarch64) ARCH=linux-aarch64 ;;
    Darwin-arm64) ARCH=osx-arm64 ;;  Darwin-x86_64) ARCH=osx-64 ;;
    *) echo "unsupported platform $(uname -s)-$(uname -m)"; exit 1 ;;
  esac
  if [ ! -x "$MM/bin/micromamba" ]; then
    mkdir -p "$MM/bin"
    curl -L# "https://micro.mamba.pm/api/micromamba/$ARCH/latest" \
        | tar -xj -C "$MM/bin" --strip-components=1 bin/micromamba
  fi
  export MAMBA_ROOT_PREFIX=$MM
  [ -x "$MM/envs/tclink/bin/python" ] || \
      "$MM/bin/micromamba" create -y -n tclink -c conda-forge python=3.11 fpylll numpy matplotlib
  PY=$MM/envs/tclink/bin/python
  command -v tmux >/dev/null || echo "note: tmux is not installed; install it with your package manager"
fi
ok "$PY" || { echo "setup failed: $PY cannot import fpylll, numpy and matplotlib"; exit 1; }

echo "export PY=$PY" > env.sh
echo
echo "python:  $PY ($("$PY" -c 'import fpylll, sys; print("fpylll", fpylll.__version__, "| python", sys.version.split()[0])'))"
echo "cores:   $("$PY" -c 'import os; print(os.cpu_count())')"
echo "disk:    $(df -h . | awk 'NR==2 {print $4 " free"}')"
echo
"$PY" run.py verify-pedersen
echo
echo "ready. Next:"
echo "  tmux new -s tc"
echo "  source env.sh && ./experiments90.sh all"
echo "detach with Ctrl-b d, reattach with: tmux attach -t tc"
