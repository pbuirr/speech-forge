#!/usr/bin/env bash
# Run the Python tests, the Node frontend tests, and (if installed) a ruff report.
# Usage: scripts/run_tests.sh [extra pytest args]
set -u
cd "$(dirname "$0")/.."

status=0

echo "== pytest"
python3 -m pytest -q "$@" || status=1

echo "== node tests"
if command -v node >/dev/null 2>&1; then
  for f in tests/*.cjs; do
    node "$f" >/dev/null || { echo "FAIL $f"; status=1; }
  done
else
  echo "node not found, skipping"
  status=1
fi

# Report only. The older code still has pyflakes warnings, so this doesn't fail the run.
echo "== ruff (pyflakes, report only)"
if command -v ruff >/dev/null 2>&1; then
  ruff check --select F --statistics . || true
else
  echo "ruff not found, skipping"
fi

if [ "$status" -eq 0 ]; then echo "All tests passed."; else echo "Some tests failed."; fi
exit "$status"
