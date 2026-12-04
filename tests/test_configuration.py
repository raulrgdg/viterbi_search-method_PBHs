"""Search configuration and campaign layout match the paper (Table I, Sec. III)."""

import numpy as np

from pbh_viterbi.campaign import assignment_for_pack, packs_for_cluster
from pbh_viterbi.config import DISTANCE_GRID, MCHIRP_GRID, SAMPLE_RATE, TSFT_LISTS, t_to_merger_for_mchirp
from pbh_viterbi.jobs import split_for_job
from pbh_viterbi.o3.packs import ALL_PACKS, PACK_WINDOWS, PAPER_PACKS, parse_pack_list


def test_population_grid():
    assert len(MCHIRP_GRID) == 20 and len(DISTANCE_GRID) == 30
    assert np.isclose(MCHIRP_GRID.min(), 2e-4) and np.isclose(MCHIRP_GRID.max(), 1e-1)
    assert np.isclose(DISTANCE_GRID.min(), 1e-4) and np.isclose(DISTANCE_GRID.max(), 0.145)


def test_tsft_lists():
    assert len(TSFT_LISTS["paper"]) == 13 and min(TSFT_LISTS["paper"]) == 2 and max(TSFT_LISTS["paper"]) == 88
    assert len(TSFT_LISTS["95"]) == 45 and len(TSFT_LISTS["90"]) == 24
    for values in TSFT_LISTS.values():
        assert list(values) == sorted(set(values))
        assert all(float(t * SAMPLE_RATE).is_integer() for t in values)  # whole number of samples per SFT


def test_tsft_lists_cover_the_mass_range():
    """Every chirp mass keeps nsigma / max >= 0.947 (0.897) with the largest Tsft <= T_lim.

    The lists were optimised for 0.95 (0.90) on a coarser mass grid and rounded to 1/8 s.
    """
    from pbh_viterbi.tsft import tsft_coverage

    mchirps = np.geomspace(2e-4, 0.1, 2000)
    assert tsft_coverage(TSFT_LISTS["95"], mchirps).min() >= 0.947
    assert tsft_coverage(TSFT_LISTS["90"], mchirps).min() >= 0.896


def test_packs():
    assert PAPER_PACKS == tuple(range(1, 109)) and ALL_PACKS == tuple(range(1, 142))
    assert sum(PACK_WINDOWS[p][1] - PACK_WINDOWS[p][0] for p in PAPER_PACKS) / 3600 > 980
    windows = sorted(PACK_WINDOWS.values())
    assert all(end - start == 32768 for start, end in windows)
    assert all(windows[i][1] <= windows[i + 1][0] for i in range(len(windows) - 1))  # no overlaps


def test_paper_campaign_packs():
    from pbh_viterbi.campaign import campaign_packs

    packs = campaign_packs("paper")
    assert len(packs) == 90 and len(campaign_packs("all")) == 108
    assert sorted({assignment_for_pack(p).cluster for p in packs}) == ["HPC1", "HPC2", "HPC3"]
    assert all(sum(assignment_for_pack(p).cluster == c for p in packs) == 30 for c in ("HPC1", "HPC2", "HPC3"))


def test_campaign_partition():
    clusters = {c: packs_for_cluster(c) for c in ("HPC1", "HPC2", "HPC3")}
    assert sorted(sum(clusters.values(), [])) == list(PAPER_PACKS)
    assert all(len(packs) == 36 for packs in clusters.values())
    assert clusters["HPC1"][:12] == list(range(1, 13))
    slices = {(a.signal_start, a.signal_end) for a in map(assignment_for_pack, PAPER_PACKS)}
    assert slices == {(0, 200), (200, 400), (400, 600)}


def test_t_to_merger():
    assert t_to_merger_for_mchirp(1e-4, framing="v13") == 1.3939520546672462e07
    assert t_to_merger_for_mchirp(1e-2, framing="v13") == 32780
    assert t_to_merger_for_mchirp(1e-2) == 32780


def test_chirping_light_masses_are_centred():
    """FLAT_MCHIRP_MAX <= Mc < LIGHT_MCHIRP_MAX: track centred on LIGHT_SIGNAL_CENTRE_HZ, never above LIGHT_SIGNAL_FMAX_HZ."""
    from pbh_viterbi.config import FMIN, LIGHT_SIGNAL_CENTRE_HZ, LIGHT_SIGNAL_FMAX_HZ, PACK_DURATION, _track_ends

    for mc in (1.12e-3, 2.24e-3, 3.17e-3, 4.47e-3):
        t = t_to_merger_for_mchirp(mc)
        f0, f1 = _track_ends(mc, t)
        assert t > PACK_DURATION and FMIN <= f0 < f1 <= LIGHT_SIGNAL_FMAX_HZ * (1 + 1e-9)
        if f1 < LIGHT_SIGNAL_FMAX_HZ * (1 - 1e-6):
            assert abs(0.5 * (f0 + f1) - LIGHT_SIGNAL_CENTRE_HZ) < 1e-6


def test_flat_light_masses_are_spread_and_clear_of_lines():
    """Mc < FLAT_MCHIRP_MAX: tracks inside FLAT_BAND_HZ, FLAT_LINE_MARGIN_HZ away from every line, all at different f."""
    from pbh_viterbi.config import FLAT_BAND_HZ, FLAT_LINE_MARGIN_HZ, FLAT_LINES_HZ, _track_ends

    masses = 1e-4 * 2.0 ** (np.arange(-2, 7) / 2)  # 5e-5 ... 8e-4, the flat masses of the grid
    centres = []
    for mc in masses:
        f0, f1 = _track_ends(mc, t_to_merger_for_mchirp(mc))
        assert FLAT_BAND_HZ[0] <= f0 < f1 <= FLAT_BAND_HZ[1]
        assert all(f1 < a - FLAT_LINE_MARGIN_HZ or f0 > b + FLAT_LINE_MARGIN_HZ for a, b in FLAT_LINES_HZ)
        centres.append(0.5 * (f0 + f1))
    centres = np.sort(centres)
    assert np.min(np.diff(centres)) > 0.5  # no two flat masses at the same frequency
    assert centres[-1] - centres[0] > 0.7 * (FLAT_BAND_HZ[1] - FLAT_BAND_HZ[0])  # spread over the band


def test_split_for_job_covers_every_target_once():
    targets = list(range(200))
    for n_jobs in (1, 7, 200, 250):
        chunks = [split_for_job(targets, n_jobs, j) for j in range(n_jobs)]
        assert sum(chunks, []) == targets


def test_parse_pack_list():
    assert parse_pack_list("1-3,7") == [1, 2, 3, 7]
    assert parse_pack_list("all") == list(ALL_PACKS)


def test_campaign_plan(tmp_path):
    """A plan folder: search packs inject the signals of their block; other roles inject nothing."""
    import pytest

    from pbh_viterbi.campaign import campaign_packs, is_plan, load_plan, plan_signal_ids, signals_per_pack

    (tmp_path / "packs.csv").write_text("pack,role,block\n1,search,0\n2,search,1\n3,search,0\n"
                                        "4,a_calibration,\n5,excluded_loud_noise,\n")
    (tmp_path / "signals.csv").write_text("signal_id,mchirp,distance,block\n0,1e-3,0.01,0\n1,1e-3,0.1,0\n"
                                          "2,1e-2,0.1,1\n1000,1e-2,0.2,1\n1001,1e-2,0.3,1\n")
    assert is_plan(tmp_path) and not is_plan(tmp_path / "missing")
    pack_block, block_ids = load_plan(tmp_path)
    assert pack_block == {1: 0, 2: 1, 3: 0} and campaign_packs(tmp_path) == [1, 2, 3]
    assert block_ids == {0: [0, 1], 1: [2, 1000, 1001]}
    assert plan_signal_ids(tmp_path, 2) == [2, 1000, 1001]
    assert signals_per_pack(tmp_path) == {1: 2, 2: 3, 3: 2}
    with pytest.raises(ValueError):
        plan_signal_ids(tmp_path, 4)  # not a search pack

    (tmp_path / "packs.csv").write_text("pack,role,block\n1,search,0\n1,search,1\n")
    with pytest.raises(ValueError):
        load_plan(tmp_path)  # repeated pack


def test_light_mass_t_to_merger_frames_the_signal():
    """Below 1e-4 Msun the signal stays inside [FMIN, FMAX] for the whole chunk (no fallback to 32780 s)."""
    import math

    from pbh_viterbi.config import DEFAULT_T_TO_MERGER, FMAX, FMIN, PACK_DURATION, t_to_merger_for_mchirp

    t_sun = 4.92549094830932e-6

    def frequency(mc, tau):
        return (5.0 / 256.0 / tau) ** 0.375 / math.pi * (t_sun * mc) ** (-0.625)

    for mc in (1.1e-5, 2.52e-5, 3.56e-5, 5.03e-5, 7.1e-5, 9.99e-5):
        t = t_to_merger_for_mchirp(mc, framing="v13")
        assert t != DEFAULT_T_TO_MERGER and t > PACK_DURATION
        assert FMIN <= frequency(mc, t) < frequency(mc, t - PACK_DURATION) <= FMAX
