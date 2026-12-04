#!/bin/bash
# Submit the injection campaign on an HTCondor cluster: one Condor cluster of
# N_JOBS jobs per pack (default 20; 18 for a plan), all packs at once (jobs are independent).
#
# Run from anywhere:
#   bash workflows/campaign/submit_condor.sh                 # the 90 packs of the paper
#   CAMPAIGN=all bash workflows/campaign/submit_condor.sh    # all 108 packs
#   PACKS="1 2 3" TSFT_LIST=90 bash workflows/campaign/submit_condor.sh
#   PBH_CONDA_ENV=vit bash workflows/campaign/submit_condor.sh  # other conda environment
#   CAMPAIGN=path/to/plan PBH_VITERBI_RESULTS=results/my_campaign \
#       bash workflows/campaign/submit_condor.sh             # a plan folder (packs.csv, signals.csv):
#                                                            # each pack injects the signals of its block
# MEMORY (default 6GB: peak RSS ~4.4 GB, and 5 GB held jobs in v1.3) is the memory request; SEARCH_ARGS (default --per-tsft-output) are extra
# options of injected_search (the per-Tsft products allow re-analysing the Tsft selection offline).
# Packs whose result file is already complete (200 rows, or the block size of a plan) are skipped, so an
# interrupted campaign can be resumed by running the same command again (after
# removing the held or failed jobs). Once every job has finished, run
# workflows/campaign/finalize.sh to merge any pack left unmerged.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../scripts/env.sh"  # activates the environment and cd to the repo root

CAMPAIGN="${CAMPAIGN:-paper}"
SEARCH_ARGS="${SEARCH_ARGS---per-tsft-output}"
N_JOBS_DEFAULT=20
if [[ -f "${CAMPAIGN}/packs.csv" && -f "${CAMPAIGN}/signals.csv" ]]; then
    SEARCH_ARGS="${SEARCH_ARGS} --campaign-plan ${CAMPAIGN}"
    N_JOBS_DEFAULT=18  # <= 10 signals per job for blocks of up to 180 signals
fi
N_JOBS="${N_JOBS:-${N_JOBS_DEFAULT}}"
declare -A EXPECTED
for item in $(python -m pbh_viterbi.campaign "${CAMPAIGN}" --signals-per-pack); do
    EXPECTED[${item%%:*}]=${item##*:}
done
PACKS="${PACKS:-${!EXPECTED[@]}}"
RESULTS_DIR="${PBH_VITERBI_RESULTS:-results}"
mkdir -p "${RESULTS_DIR}/logs"
for pack in $(tr ' ' '\n' <<< "${PACKS}" | sort -n); do
    expected="${EXPECTED[${pack}]:?pack ${pack} is not in campaign ${CAMPAIGN}}"
    out="${RESULTS_DIR}/search/search_results_injected_pack-${pack}.csv"
    if [[ -f "${out}" && "$(($(wc -l < "${out}") - 1))" -ge "${expected}" ]]; then
        echo "pack ${pack} already complete, skipped"
        continue
    fi
    condor_submit "pack=${pack}" "n_jobs=${N_JOBS}" "tsft_list=${TSFT_LIST:-95}" "sft_method=${SFT_METHOD:-fast}" \
        "conda_env=${PBH_CONDA_ENV:-pbh-viterbi}" "results_dir=${RESULTS_DIR}" \
        "memory=${MEMORY:-6GB}" "search_args=${SEARCH_ARGS}" \
        workflows/condor/injected_search.sub | tail -1
done
