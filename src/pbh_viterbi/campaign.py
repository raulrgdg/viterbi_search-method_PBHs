"""Layout of the 600-signal injection campaign.

The 108 O3b packs are cycled in blocks of 36: within each block, the first 12
packs inject the signals [0, 200) of the population, the next 12 the signals
[200, 400) and the last 12 the signals [400, 600). In the paper each third
ran on a different cluster (HPC1 = LIGO Caltech, HPC2 = IFT Madrid,
HPC3 = MareNostrum 5); with in-memory SFTs any single cluster or machine can
run the whole campaign.

    HPC1  packs 1-12, 37-48, 73-84    signals [0, 200)
    HPC2  packs 13-24, 49-60, 85-96   signals [200, 400)
    HPC3  packs 25-36, 61-72, 97-108  signals [400, 600)

The paper campaign used 90 of the packs, meant as 30 per slice but run by
mistake with 32, 28 and 30. The default campaign of v1.1 (PAPER_CAMPAIGN_PACKS)
keeps 30 packs per slice, i.e. every signal in exactly 30 noise realisations:
the paper packs with 80 and 81 moved out of HPC1 and 89 and 90 added to HPC2
(88 of the 90 packs are shared with the paper, so a re-run is directly
comparable). ``campaign_packs("all")`` uses the 108 packs (36 realisations per signal).

A campaign can also follow a plan folder (``campaign_packs(<folder>)``, ``--campaign-plan``) with
two CSV files:

    packs.csv    pack, role, block    the packs with role "search" inject the signals of their block
    signals.csv  signal_id, mchirp, distance (Mpc), block

so any signal list and any of the 141 packs can be used, with blocks of any size.
"""

import csv
from dataclasses import dataclass
from pathlib import Path

from pbh_viterbi.o3.packs import PAPER_PACKS

PACKS_PER_CYCLE = 36
PACKS_PER_CLUSTER_PER_CYCLE = 12

CLUSTERS = (
    {"cluster": "HPC1", "scheduler": "condor", "signal_start": 0, "signal_end": 200},
    {"cluster": "HPC2", "scheduler": "slurm", "signal_start": 200, "signal_end": 400},
    {"cluster": "HPC3", "scheduler": "slurm", "signal_start": 400, "signal_end": 600},
)

# Packs of the paper campaign, 30 per slice. The paper
# (paper_data/search_results/injected_search_O3b_H1_90packs.csv) used 73-81 in HPC1 and 85-88 in HPC2.
PAPER_CAMPAIGN_PACKS = (
    tuple(range(1, 12)) + tuple(range(37, 49)) + tuple(range(73, 80))  # HPC1: 30 packs
    + tuple(range(13, 25)) + tuple(range(49, 61)) + tuple(range(85, 91))  # HPC2: 30 packs
    + tuple(range(25, 37)) + tuple(range(61, 67)) + tuple(range(68, 73)) + tuple(range(97, 104))  # HPC3: 30 packs
)


@dataclass(frozen=True)
class Assignment:
    pack: int
    cluster: str
    scheduler: str
    signal_start: int
    signal_end: int


def assignment_for_pack(pack):
    """Signal slice (and paper cluster) assigned to one pack."""
    if pack not in PAPER_PACKS:
        raise ValueError(f"The injection campaign uses packs 1-{max(PAPER_PACKS)}, got {pack}")
    slot = ((pack - 1) % PACKS_PER_CYCLE) // PACKS_PER_CLUSTER_PER_CYCLE
    return Assignment(pack=pack, **CLUSTERS[slot])


def packs_for_cluster(cluster):
    """Packs assigned to one slice (HPC1, HPC2 or HPC3)."""
    packs = [p for p in PAPER_PACKS if assignment_for_pack(p).cluster == cluster.upper()]
    if not packs:
        raise ValueError(f"Unknown cluster {cluster!r}; expected one of HPC1, HPC2, HPC3.")
    return packs


def is_plan(name):
    """True if ``name`` is a plan folder (it holds packs.csv and signals.csv)."""
    return (Path(str(name)) / "packs.csv").is_file() and (Path(str(name)) / "signals.csv").is_file()


def _read_csv(path):
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def load_plan(plan_dir):
    """``({pack: block}, {block: [signal_id, ...]})`` of the search packs and signals of a plan folder."""
    plan_dir = Path(plan_dir)
    if not is_plan(plan_dir):
        raise ValueError(f"{plan_dir} is not a campaign plan (packs.csv and signals.csv)")
    from pbh_viterbi.o3.packs import ALL_PACKS

    pack_block = {}
    for row in _read_csv(plan_dir / "packs.csv"):
        if row["role"] == "search":
            pack = int(row["pack"])
            if pack not in ALL_PACKS or pack in pack_block:
                raise ValueError(f"pack {pack} of {plan_dir}/packs.csv is unknown or repeated")
            pack_block[pack] = int(row["block"])
    signals = {}
    for row in _read_csv(plan_dir / "signals.csv"):
        signals.setdefault(int(row["block"]), []).append(int(row["signal_id"]))
    missing = sorted(set(pack_block.values()) - set(signals))
    if missing:
        raise ValueError(f"blocks {missing} of {plan_dir}/packs.csv have no signals")
    return pack_block, {b: sorted(ids) for b, ids in signals.items()}


def plan_signal_ids(plan_dir, pack):
    """Signal ids injected into one pack by a plan."""
    pack_block, signals = load_plan(plan_dir)
    if int(pack) not in pack_block:
        raise ValueError(f"pack {pack} is not a search pack of the plan {plan_dir}")
    return signals[pack_block[int(pack)]]


def signals_per_pack(name="paper"):
    """``{pack: number of signals}`` of a campaign (paper slices hold 200 signals)."""
    if is_plan(name):
        pack_block, signals = load_plan(name)
        return {p: len(signals[b]) for p, b in sorted(pack_block.items())}
    return {p: 200 for p in campaign_packs(name)}


def campaign_packs(name="paper"):
    """Packs of a campaign: "paper" (the 90 packs of the paper), "all" (the 108 paper packs) or a plan folder.

    Packs 109-141 (added in v1.1) are used for the noise background and the
    noise search only, unless a plan assigns them.
    """
    if is_plan(name):
        return sorted(load_plan(name)[0])
    if name == "paper":
        return sorted(PAPER_CAMPAIGN_PACKS)
    if name == "all":
        return list(PAPER_PACKS)
    raise ValueError(f"Unknown campaign {name!r}; expected 'paper', 'all' or a plan folder.")


if __name__ == "__main__":
    import sys

    name = sys.argv[1] if len(sys.argv) > 1 else "paper"
    if "--signals-per-pack" in sys.argv[2:]:  # "pack:n" pairs, used by the submit/finalize scripts
        print(*(f"{p}:{n}" for p, n in signals_per_pack(name).items()))
    else:
        print(*campaign_packs(name))
