#!/usr/bin/env bash
set -euo pipefail

# Build a dual-profile (`audit` or `full`) RO-Crate 1.2 package for cft-lmbench.
# Heavy outputs MUST live on WSL ext4 (e.g. /root/cft-llm-work/ro-crate/), never /mnt/c.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"

PYTHON="${PYTHON:-}"
if [ -z "$PYTHON" ]; then
    if [ -x "/root/cft-llm-work/venv/bin/python" ]; then
        PYTHON="/root/cft-llm-work/venv/bin/python"
    else
        PYTHON="$(command -v python3)"
    fi
fi

PROFILE="audit"
VERSION="1.3.0"
OUT_BASE="/root/cft-llm-work/ro-crate"
EXTRA_ARGS=()

while [ $# -gt 0 ]; do
    case "$1" in
        --profile)  [ $# -ge 2 ] || { echo "FATAL: --profile requires an argument" >&2; exit 2; }; PROFILE="$2"; shift 2 ;;
        --version)  [ $# -ge 2 ] || { echo "FATAL: --version requires an argument" >&2; exit 2; }; VERSION="$2"; shift 2 ;;
        --out-base) [ $# -ge 2 ] || { echo "FATAL: --out-base requires an argument" >&2; exit 2; }; OUT_BASE="$2"; shift 2 ;;
        *) EXTRA_ARGS+=("$1"); shift ;;
    esac
done

OUT_DIR="${OUT_BASE}/cft-lmbench-v${VERSION}-${PROFILE}"
echo "[build_rocrate] Building ${PROFILE} RO-Crate v${VERSION} -> ${OUT_DIR}"

"$PYTHON" -B -m cft_lmbench.rocrate build \
    --repo-dir "$REPO_ROOT" \
    --out-dir "$OUT_DIR" \
    --profile "$PROFILE" \
    --version "$VERSION" \
    "${EXTRA_ARGS[@]}"

echo "[build_rocrate] Running read-only validate.sh..."
PYTHON="$PYTHON" bash "$OUT_DIR/validate.sh"
echo "[build_rocrate] PASS: ${OUT_DIR}"
