#!/usr/bin/env sh
# Regenerate requirements.txt (used by the Render build) from uv.lock.
# Run after any dependency change:  ./scripts/export-requirements.sh
set -e
cd "$(dirname "$0")/.."
{
  echo "# Generated from uv.lock by scripts/export-requirements.sh - do not edit by hand."
  echo "--extra-index-url https://download.pytorch.org/whl/cpu"
  uv export --no-dev --no-hashes --no-emit-project --no-header --format requirements-txt
} > requirements.txt
