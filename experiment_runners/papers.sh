#!/usr/bin/env bash
set -euo pipefail

PAPERS=(
  adaptive-pruning
  all-in-one
  bam
  bbox
  bridging-data-gaps
  fre
  ftrl
  lbcs
  lca-on-the-line
  mechanistic-understanding
  pinn
  rice
  robust-clip
  sample-specific-masks
  sapg
  sequential-neural-score-estimation
  stay-on-topic-with-classifier-free-guidance
  stochastic-interpolants
  test-time-model-adaptation
  what-will-my-model-forget
)

run_papers() {
  local label="$1" entrypoint="$2"
  shift 2
  if (( $# == 0 )); then
    set -- "${PAPERS[@]}"
  fi

  local python="${PYTHON:-python}" stage="${REPROAGENT_STAGE:-repair}"
  local paper run_id status first_failure=0 failures=0
  for paper in "$@"; do
    run_id="${label}_${paper//-/_}_$(date +%Y%m%d_%H%M%S)"
    echo "[ReproAgent/$label] $paper -> $run_id"
    if "$python" -u "$entrypoint" "$paper" --run-id "$run_id" --stage "$stage"; then
      continue
    else
      status=$?
    fi

    printf '[ReproAgent/%s] failed: paper=%s run_id=%s exit=%d\n' "$label" "$paper" "$run_id" "$status" >&2
    # Preserve fail-fast by default. Missing tools and signal exits always stop the suite.
    if [[ "${REPROAGENT_KEEP_GOING:-0}" != 1 ]] || (( status == 126 || status == 127 || status > 128 )); then
      return "$status"
    fi
    if (( failures == 0 )); then
      first_failure=$status
    fi
    failures=$((failures + 1))
  done

  if (( failures )); then
    printf '[ReproAgent/%s] %d of %d cases failed\n' "$label" "$failures" "$#" >&2
  fi
  return "$first_failure"
}
