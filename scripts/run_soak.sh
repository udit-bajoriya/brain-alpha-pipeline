#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="/Users/uditbajoriya/Desktop/worldquant/brain-alpha-pipeline"
cd "$PROJECT_DIR"

# FIX-12: caffeinate -is prevents both idle sleep and AC-power system sleep
exec caffeinate -is "$PROJECT_DIR/.venv/bin/brainctl" run-worker "$@"
