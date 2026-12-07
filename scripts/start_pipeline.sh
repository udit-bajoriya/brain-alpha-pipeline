#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="/Users/uditbajoriya/Desktop/worldquant/brain-alpha-pipeline"
cd "$PROJECT_DIR"

echo "==> 1/5 Authenticating (will auto-open browser if Persona biometric auth is required)..."
"$PROJECT_DIR/.venv/bin/brainctl" reauth

echo "==> 2/5 Syncing BRAIN datasets & data fields..."
"$PROJECT_DIR/.venv/bin/brainctl" sync-fields

echo "==> 3/5 Syncing Power Pool themes..."
"$PROJECT_DIR/.venv/bin/brainctl" themes sync

echo "==> 4/5 Syncing existing active BRAIN alphas & PnLs..."
"$PROJECT_DIR/.venv/bin/brainctl" sync-alphas

echo "==> 5/5 Seeding starter blueprints & starting worker under caffeinate -is..."
"$PROJECT_DIR/.venv/bin/brainctl" seed-blueprints
exec caffeinate -is "$PROJECT_DIR/.venv/bin/brainctl" run-worker
