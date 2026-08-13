#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# Two-minute demo: build the whole pipeline, then start the API and dashboard.
#
#   ./scripts/demo.sh              # fast demo profile (500 students x 8 weeks)
#   ./scripts/demo.sh base.yaml    # full profile (1200 students x 12 weeks)
# ---------------------------------------------------------------------------
set -euo pipefail

CONFIG="${1:-demo.yaml}"
API_PORT="${API_PORT:-8000}"
WEB_PORT="${WEB_PORT:-3000}"

cd "$(dirname "$0")/.."
export HATF_CONFIG="$CONFIG"

if ! command -v uv >/dev/null 2>&1; then
  echo "uv is required: https://docs.astral.sh/uv/getting-started/installation/" >&2
  exit 1
fi

step() { printf '\n\033[36m==> %s\033[0m\n' "$1"; }

step "Installing dependencies"
uv sync

step "Generating synthetic LMS data ($CONFIG)"
uv run python -m src.data.generate_synthetic --config "$CONFIG"

step "Building leakage-free temporal features"
uv run python -m src.features.build_features --config "$CONFIG"

step "Training HATF (CPU)"
uv run python -m src.models.train --config "$CONFIG"

step "Precomputing cohort predictions"
uv run python -m src.models.predict --config "$CONFIG"

step "Generating sample explanation artifacts"
uv run python -m scripts.generate_sample_outputs --config "$CONFIG"

step "Installing dashboard dependencies"
(cd frontend && npm install --no-audit --no-fund)

step "Starting API on http://localhost:${API_PORT}/docs"
uv run uvicorn src.api.main:app --port "$API_PORT" --host 127.0.0.1 &
API_PID=$!
trap 'kill $API_PID 2>/dev/null || true' EXIT INT TERM
sleep 5

step "Starting dashboard on http://localhost:${WEB_PORT}  (Ctrl-C to stop both)"
cd frontend && npm run dev -- -p "$WEB_PORT"
