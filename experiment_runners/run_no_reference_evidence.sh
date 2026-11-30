#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

source experiment_runners/papers.sh

unset PAPERBENCH_REPRO_DISABLE_IMPLEMENTATION_REQUIREMENTS

run_papers no_reference_evidence ablation/no_reference_evidence/run_ablation.py "$@"
