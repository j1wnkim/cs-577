#!/usr/bin/env bash
# Run Jev and GLM-5.3 directly on the post-cutoff SCOTUS OT2026 set, then score.
#   bash scripts/run_scotus_direct.sh probe   # 3 snippets per model, to check keys and output
#   bash scripts/run_scotus_direct.sh run     # everything (about 666 Jev requests and 666 GLM calls)
#   bash scripts/run_scotus_direct.sh score   # rescore what is stored, no API calls
# Keys are read from the environment or prompted for without echo; they are never written to disk.
# Optional: export NOUS_API_KEY=... to also recheck Llama-3.3-70B and GPT-4o-mini one snippet per call.
set -euo pipefail
cd "$(dirname "$0")/.."
ask() {
  local var=$1 label=$2
  if [ -z "${!var:-}" ]; then read -r -s -p "Paste your $label key, then Enter: " "$var"; echo; export "$var"; fi
  [ -n "${!var:-}" ] || { echo "No $label key given."; exit 1; }
}
case "${1:-run}" in
  probe) ask TYPESAFE_API_KEY "TypeSafe Jev"; ask ZAI_API_KEY "Z.ai"
         python3 scripts/run_scotus_direct.py --stages jev,glm --conds masked --limit 3
         echo "Probe OK. Stored answers are kept and reused by the full run." ;;
  run)   ask TYPESAFE_API_KEY "TypeSafe Jev"; ask ZAI_API_KEY "Z.ai"
         python3 scripts/run_scotus_direct.py --stages jev,glm,nous,score ;;
  score) python3 scripts/run_scotus_direct.py --stages score ;;
  *) echo "usage: bash scripts/run_scotus_direct.sh [probe|run|score]"; exit 1 ;;
esac
