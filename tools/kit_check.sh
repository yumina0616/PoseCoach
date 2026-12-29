#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p results
MODEL="${1:-$HOME/Workspace/dx-all-suite/workspace/res/models/yolo26s-pose.dxnn}"
python3 tools/probe.py --model "$MODEL" | tee results/environment.txt
if [[ ! -f "$MODEL" ]]; then echo "Missing model: $MODEL"; exit 1; fi
if ! parse_model -m "$MODEL" -v 2>&1 | tee results/model_info.txt; then exit 1; fi
if ! run_model -m "$MODEL" -l 100 2>&1 | tee results/benchmark.txt; then exit 1; fi
echo "Kit command-line probe complete. Inspect results; benchmark is not app FPS."
