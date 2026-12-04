"""Paper threshold and result-file handling."""

import csv

import pandas as pd

from pbh_viterbi import results
from pbh_viterbi.paths import PAPER_DATA_DIR
from pbh_viterbi.threshold import is_candidate, load_threshold


SEARCH = PAPER_DATA_DIR / "search_results"


def test_paper_threshold_far():
    threshold = load_threshold(PAPER_DATA_DIR / "calibration" / "far_threshold.json")
    noise = pd.read_csv(SEARCH / "noise_search_O3b_H1_108packs.csv")
    signal = pd.read_csv(SEARCH / "injected_search_O3b_H1_90packs.csv")
    assert is_candidate(threshold, noise.nmse, noise.nsigma).sum() == 4  # 4 / 108 = 3.7%
    assert is_candidate(threshold, signal.nmse, signal.nsigma).sum() == 9940


def test_campaign_files():
    campaign = pd.read_csv(SEARCH / "injected_search_O3b_H1_90packs.csv")
    assert campaign.pack.nunique() == 90 and len(campaign) == 18004
    assert set(campaign.cluster) == {"HPC1", "HPC2", "HPC3"}
    assert pd.read_csv(SEARCH / "noise_search_O3b_H1_108packs.csv").pack.nunique() == 108


def test_distance_reach_example():
    """Worked example of the Wilson-interval note: Mc = 0.0178 Msun."""
    from pbh_viterbi.sensitivity import distance_reach

    threshold = load_threshold(PAPER_DATA_DIR / "calibration" / "far_threshold.json")
    signal = pd.read_csv(SEARCH / "injected_search_O3b_H1_90packs.csv")
    recovered = is_candidate(threshold, signal.nmse, signal.nsigma)
    reach = distance_reach(signal.mchirp, signal.distance, recovered, method="cumulative").set_index("mchirp")
    row = reach.loc[reach.index[(reach.index - 0.0177945131298806).__abs__().argmin()]]
    assert round(row.d95 * 1e3, 2) == 107.71
    assert round(row.d95_low * 1e3, 2) == 100.0
    assert round(row.d95_high * 1e3, 2) == 107.71


def test_efficiency_reach_follows_the_points():
    """d95 from the per-distance efficiency: log-d crossing of 95%, independent of the points below it."""
    from pbh_viterbi.sensitivity import distance_reach

    d = [1.0, 2.0, 4.0, 8.0]
    k = [100, 100, 90, 0]  # 100 injections per distance; 95% crossed halfway (in log d) between 2 and 4
    rows = [(1e-2, di, i < ki) for di, ki in zip(d, k) for i in range(100)]
    df = pd.DataFrame(rows, columns=["mchirp", "distance", "rec"])
    r = distance_reach(df.mchirp, df.distance, df.rec).iloc[0]
    assert abs(r.d95 - 2 ** 1.5) < 1e-9
    assert r.d95_low < r.d95 < r.d95_high and not r.censored
    # More saturated injections at small distance do not move it (they did with the cumulative fraction).
    near = pd.DataFrame([(1e-2, 0.1 * j, True) for j in range(1, 8) for _ in range(100)], columns=df.columns)
    both = pd.concat([near, df])
    assert abs(distance_reach(both.mchirp, both.distance, both.rec).iloc[0].d95 - 2 ** 1.5) < 1e-9
    assert distance_reach(both.mchirp, both.distance, both.rec, method="cumulative").iloc[0].d95 == 4.0
    # An inversion (noise) is pooled by the non-increasing fit.
    k2 = [100, 93, 100, 0]
    df2 = pd.DataFrame([(1e-2, di, i < ki) for di, ki in zip(d, k2) for i in range(100)], columns=df.columns)
    assert distance_reach(df2.mchirp, df2.distance, df2.rec).iloc[0].d95 > 2.0


def test_shards_are_merged(tmp_path, monkeypatch):
    monkeypatch.setattr(results, "SHARDS_DIR", tmp_path / "shards")
    monkeypatch.setattr(results, "SEARCH_RESULTS_DIR", tmp_path / "search")
    search = {"candidate": True, "nmse": 1e-3, "nsigma": 5.0, "mass": 1e-2, "tsft": 9, "status": "candidate_found"}
    name = results.csv_name(injected=True, pack=1)
    for job in range(3):
        row = results.result_row(1, search, injected=True, mchirp=1e-2, distance=0.01 * (job + 1))
        results.append_rows([row], results.shard_path(name, 3, job))
        results.finish_shard(name, 3, job)

    merged = list(csv.DictReader((tmp_path / "search" / name).open()))
    assert [row["distance"] for row in merged] == ["0.01", "0.02", "0.03"]
    assert not list((tmp_path / "shards").glob("*.csv"))
