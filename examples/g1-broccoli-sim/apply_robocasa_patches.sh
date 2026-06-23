#!/usr/bin/env bash
# Apply G1 + InspireHands + PnPBroccoliToTray patches to robocasa-gr1-tabletop-tasks.
set -euo pipefail

DEMO_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$DEMO_DIR/../.." && pwd)"
ROBOCASA="$REPO_ROOT/external_dependencies/robocasa-gr1-tabletop-tasks"
PATCH="$DEMO_DIR/patches/robocasa-g1-inspire.patch"

if [[ ! -d "$ROBOCASA" ]]; then
  echo "RoboCasa repo missing: $ROBOCASA"
  echo "Run: bash examples/g1-broccoli-sim/run_baseline.sh --setup"
  exit 1
fi

if grep -q "PnPBroccoliToTray" "$ROBOCASA/robocasa/__init__.py" 2>/dev/null; then
  echo "RoboCasa G1+Inspire patches already applied."
  exit 0
fi

if [[ ! -f "$PATCH" ]]; then
  echo "Patch file missing: $PATCH"
  exit 1
fi

echo "Applying RoboCasa patches from $PATCH ..."
git -C "$ROBOCASA" apply --check "$PATCH"
git -C "$ROBOCASA" apply "$PATCH"
echo "Done."
