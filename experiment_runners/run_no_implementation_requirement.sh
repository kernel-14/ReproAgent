#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

source experiment_runners/papers.sh

export PAPERBENCH_REPRO_DISABLE_IMPLEMENTATION_REQUIREMENTS=1

run_papers no_implementation_requirement ablation/no_implementation_requirement/run_ablation.py "$@"
