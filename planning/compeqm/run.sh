#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

if [[ $# -lt 2 ]]; then
    echo "Usage: $0 {train|eval} {medium|large|giant} [Python script options]" >&2
    exit 2
fi
mode=$1
maze=$2
shift 2
case "$mode" in train|eval) ;; *) echo "Choose train or eval." >&2; exit 2 ;; esac
case "$maze" in medium|large|giant) ;; *) echo "Choose medium, large, or giant." >&2; exit 2 ;; esac
exec "${PYTHON:-python}" -u "$mode.py" --env "pointmaze-${maze}-stitch-v0" "$@"
