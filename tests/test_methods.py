"""
Values pinned to the CRITIC calculation file (Medan density 8,945 persons/km2).

Regression tests for ZB-CRITIC-SAW.

They pin the code to independently computed reference numbers:
- the team's Excel workbook v2 (CRITIC/Entropy weights, F1/F2 fares), and
- the published paper-1 article (Hikmawati et al., 2026, IJTDI 10(1):130-147).

Run with plain Python (no pytest needed):   python tests/test_methods.py
or with pytest if available:                 pytest -q tests
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))

import experiments as E  # noqa: E402
import methods as M      # noqa: E402

DS = E.load_dataset(os.path.join(ROOT, "data", "data_v3.csv"))
A, B = E.SCENARIOS["A"], E.SCENARIOS["B"]


def close(a, b, tol):
    return np.allclose(np.asarray(a, float), np.asarray(b, float), atol=tol)


def test_critic_matches_workbook_v2():
    assert close(M.critic_weights(DS.X, A), [0.3019, 0.3278, 0.3703], 1e-4)
    assert close(M.critic_weights(DS.X, B), [0.3068, 0.4115, 0.2817], 1e-4)


def test_entropy_matches_workbook_v2():
    assert close(M.entropy_weights(DS.X, A), [0.1138, 0.4990, 0.3872], 1e-4)
    assert close(M.entropy_weights(DS.X, B), [0.1141, 0.4977, 0.3883], 1e-4)


def test_fares_match_workbook_v2():
    V = M.run_pipeline(DS.X, A, "CRITIC")["V"]
    f1 = M.round_fare(M.fare_zone_mean_scaling(V, DS.zmin))
    f2 = M.round_fare(M.fare_zone_interpolation(V, DS.zmin, DS.zmax))
    assert close(f1, [10270, 6800, 5370, 8930, 13930, 6740, 8540, 6880, 8670], 0.5)
    assert close(f2, [9760, 8510, 8000, 9280, 11200, 8490, 9870, 8540, 9190], 0.5)


def test_rank_agreement_matches_experiment_document():
    rc = M.run_pipeline(DS.X, A, "CRITIC")["rank"]
    re_ = M.run_pipeline(DS.X, A, "Entropy")["rank"]
    assert abs(M.spearman(rc, re_) - 0.9667) < 1e-4
    assert abs(M.kendall(rc, re_) - 0.8889) < 1e-4


def test_paper1_reproduction():
    s0 = pd.read_csv(os.path.join(ROOT, "data", "s0_paper1_original.csv"))
    X1, b1, w1 = E.paper1_matrix(s0)
    V = M.saw_scores(X1, b1, w1)
    assert close(V, [0.7012, 0.6409, 0.7230, 0.7772, 0.8661], 2e-4)
    cc = M.topsis_scores(X1, b1, w1)
    assert close(cc, [0.3288, 0.2946, 0.3317, 0.3632, 0.6666], 5e-4)
    ahp = M.ahp_weights(E.PAPER1_PAIRWISE, "approx")
    assert close(ahp["w"], [0.4216, 0.3348, 0.1586, 0.0848], 2e-4)
    assert abs(ahp["CR"] - 0.0834) < 2e-4


def test_batch_equals_single():
    rng = np.random.default_rng(0)
    Xs = DS.X[None] * rng.uniform(0.9, 1.1, size=(50,) + DS.X.shape)
    for b in (A, B):
        wb = M.critic_weights_batch(Xs, b)
        eb = M.entropy_weights_batch(Xs, b)
        for k in range(50):
            assert close(wb[k], M.critic_weights(Xs[k], b), 1e-12)
            assert close(eb[k], M.entropy_weights(Xs[k], b), 1e-12)


def test_f2_and_f3_always_within_zone():
    rng = np.random.default_rng(1)
    for _ in range(200):
        V = rng.uniform(0, 1, size=DS.zmin.size)
        assert M.within_bounds(M.fare_zone_interpolation(V, DS.zmin, DS.zmax), DS.zmin, DS.zmax).all()
        assert M.within_bounds(M.fare_absolute_interpolation(V, DS.zmin, DS.zmax), DS.zmin, DS.zmax).all()


def test_weights_sum_to_one():
    for b in (A, B):
        for m in M.WEIGHTING_METHODS:
            assert abs(M.compute_weights(DS.X, b, m).sum() - 1) < 1e-12


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"PASS  {t.__name__}")
    print(f"All {len(tests)} tests passed.")
