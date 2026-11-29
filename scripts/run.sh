#!/usr/bin/env bash
# Our method end to end on the benchmark in $LRA_WORK/data/benchmark.jsonl (README.md, "Running it"):
#   1. preprocess the benchmark's own proofs with no model call            -> $LRA_WORK/preprocess/start.jsonl
#   2. score that start on every listed version (no model call)            -> $LRA_WORK/base.jsonl, data/reference_heartbeats.json
#   3. golf through OpenRouter, at most US$3 per problem                   -> $LRA_WORK/golf/final.jsonl
#   4. the submission: final.jsonl's rows, statement and upload filter checked -> $LRA_WORK/submission.jsonl
# Each step is skipped when its output exists, so a stopped run is resumed by running this again.
#   source env.sh && scripts/run.sh
# PREPROCESS_ARGS / SCHEME_ARGS add options to steps 1 and 3 (a quick rehearsal: "--compiles 20" and
# "--compile-scale 0.02 --category-minutes 1"); leave them unset for the real run.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${LRA_WORK:?source env.sh first}" "${OPENROUTER_API_KEY:?OPENROUTER_API_KEY is not set (env.sh reads it from a file)}"
CORES=${CORES:-16-127}
# Each corpus's trees newest first: preprocessing measures a problem on its first listed tree, the newest listed one.
REPOS=$("$PYTHON" -c "import sys; sys.path.insert(0, 'scripts'); from golf_mix import newest_first; print(' '.join(newest_first(open('$LRA_WORK/repos.args').read().split())))")
mkdir -p "$LRA_WORK/preprocess"
log() { echo "$(date +'%F %T') $*"; }

if [ ! -s "$LRA_WORK/start.jsonl" ]; then
  log "1/4 preprocess (no model)"
  taskset -c "$CORES" nice -n 10 "$PYTHON" scripts/preprocess.py --benchmark "$LRA_WORK/data/benchmark.jsonl" \
    --out "$LRA_WORK/preprocess" $REPOS --lake "$LAKE" --elan-home "$ELAN_HOME" \
    --olean-cache "$OLEAN_CACHE" --jobs 16 --parallel 4 ${PREPROCESS_ARGS:-} > "$LRA_WORK/preprocess.log" 2>&1
  cp "$LRA_WORK/preprocess/start.jsonl" "$LRA_WORK/start.jsonl"
fi
if [ ! -s "$LRA_WORK/base.jsonl" ]; then
  log "2/4 score the start (no model)"
  "$PYTHON" scripts/make_base.py --cores "$CORES"
fi
log "3/4 golf (OpenRouter, at most US\$3 per problem)"
"$PYTHON" scripts/golf_mix.py --cores "$CORES" ${SCHEME_ARGS:-} > "$LRA_WORK/plan.json"
"$PYTHON" scripts/golf_mix.py --cores "$CORES" ${SCHEME_ARGS:-} --execute 2>&1 | tee -a "$LRA_WORK/golf.log"
log "4/4 submission"
"$PYTHON" scripts/make_submission.py --run "$LRA_WORK/golf" --out "$LRA_WORK/submission.jsonl"
"$PYTHON" scripts/budget_summary.py "$LRA_WORK/golf" | tee "$LRA_WORK/budget_summary.txt"
log "done: $LRA_WORK/submission.jsonl"
