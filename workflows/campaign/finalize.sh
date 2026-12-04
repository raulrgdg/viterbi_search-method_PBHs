#!/bin/bash
# Merge the shards of every campaign pack whose jobs have all finished.
#
# Each job merges its pack when it is the last one to finish, but on a shared
# filesystem two jobs can miss each other's .done marker and leave the pack
# unmerged. Run this once the campaign has finished (it is harmless to repeat):
#   bash workflows/campaign/finalize.sh            # N_JOBS=20 jobs per pack
#   CAMPAIGN=path/to/plan PBH_VITERBI_RESULTS=results/my_campaign \
#       bash workflows/campaign/finalize.sh        # a plan folder: N_JOBS=18, block sizes
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../scripts/env.sh"  # activates the environment and cd to the repo root

CAMPAIGN="${CAMPAIGN:-paper}"
N_JOBS_DEFAULT=20
[[ -f "${CAMPAIGN}/packs.csv" && -f "${CAMPAIGN}/signals.csv" ]] && N_JOBS_DEFAULT=18
PAIRS="$(python -m pbh_viterbi.campaign "${CAMPAIGN}" --signals-per-pack)"
if [[ -n "${PACKS:-}" ]]; then  # keep only the requested packs
    PAIRS="$(for p in ${PACKS}; do tr ' ' '\n' <<< "${PAIRS}" | grep "^${p}:"; done)"
fi
python - "${N_JOBS:-${N_JOBS_DEFAULT}}" ${PAIRS} <<'PY'
import logging, sys
from pbh_viterbi.paths import SEARCH_RESULTS_DIR
from pbh_viterbi.results import (FIELDNAMES, PER_TSFT_FIELDNAMES, csv_name, merge_shards_if_ready,
                                  per_tsft_csv_name, shard_path)

logging.basicConfig(level=logging.WARNING)
n_jobs = int(sys.argv[1])
expected = {int(p): int(n) for p, n in (item.split(":") for item in sys.argv[2:])}
packs = sorted(expected)
complete, pending, per_tsft_packs = 0, [], 0
for pack in packs:
    # main result file and, if the jobs wrote it (--per-tsft-output), the per-Tsft file
    for name, fields in ((csv_name(injected=True, pack=pack), FIELDNAMES),
                         (per_tsft_csv_name(injected=True, pack=pack), PER_TSFT_FIELDNAMES)):
        if any(shard_path(name, n_jobs, j).exists() for j in range(n_jobs)):
            merge_shards_if_ready(name, n_jobs, fields)
    output = SEARCH_RESULTS_DIR / csv_name(injected=True, pack=pack)
    rows = sum(1 for _ in output.open()) - 1 if output.exists() else 0
    per_tsft_packs += (SEARCH_RESULTS_DIR / per_tsft_csv_name(injected=True, pack=pack)).exists()
    if rows >= expected[pack]:
        complete += 1
    else:
        pending.append(f"{pack}({rows})")
print(f"{complete}/{len(packs)} packs complete; per-Tsft files for {per_tsft_packs} packs")
if pending:
    print("incomplete (rows):", *pending)
PY
