#!/usr/bin/env bash
set -euo pipefail
root=.
if [[ $0 == */* ]]; then root=${0%/*}; fi
exec "${PYTHON:-python3}" "$root/run_suite.py" "$@"
