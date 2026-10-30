#!/usr/bin/env bash
# =============================================================================
# Run Example API Taurus Load & Stress Test (Locust Engine)
# =============================================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

PUSH_HUB=false
ARGS=()

for arg in "$@"; do
    case "$arg" in
        --hub|--push-hub)
            PUSH_HUB=true
            ;;
        *)
            ARGS+=("$arg")
            ;;
    esac
done

if [ "$PUSH_HUB" = true ]; then
    export BENCHMARK_HUB_AUTO_PUSH=true
fi

echo "=========================================================="
echo " Executing Taurus Load Orchestration (Locust Engine)"
echo " Config: $SCRIPT_DIR/taurus.yaml"
echo "=========================================================="

EXIT_CODE=0
if [ ${#ARGS[@]} -eq 0 ]; then
    bzt taurus.yaml || EXIT_CODE=$?
else
    bzt taurus.yaml "${ARGS[@]}" || EXIT_CODE=$?
fi

echo ""
echo "=========================================================="
echo " Generating HTML, Markdown & Benchmark Hub Telemetry"
echo "=========================================================="
python3 "$SCRIPT_DIR/generate_report.py" || true

exit $EXIT_CODE
