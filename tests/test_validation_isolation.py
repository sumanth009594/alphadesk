"""Regression tests for temporal isolation and fail-closed validation."""
import numpy as np
import pytest

from alphadesk import portfolio, synth
from alphadesk.evaluator import Desk, Config
from alphadesk.thresholdout import Thresholdout
from alphadesk.triallog import TrialLog
from alphadesk.selftest import card


@pytest.mark.parametrize("hold", [1, 2, 3, 5])
@pytest.mark.parametrize("start,end", [(0, 6), (3, 9)])
def test_portfolio_never_counts_returns_outside_window(hold, start, end):
    sig = np.tile(np.arange(20, dtype=float), (12, 1))
    ret = np.zeros_like(sig)
    changed = ret.copy()
    changed[:start, -2:] = 0.05
    changed[end:, -2:] = 0.10
    ref = portfolio.long_short(sig, ret, hold=hold, start=start, end=end, cost_bps=15)
    out = portfolio.long_short(sig, changed, hold=hold, start=start, end=end, cost_bps=15)
    for name, vals in out.items():
        assert np.isnan(vals[:start]).all()
        assert np.isnan(vals[end:]).all()
        np.testing.assert_array_equal(vals, ref[name])
    assert np.isfinite(out["net"][start + 1:end]).all()


def test_missing_rebalance_closes_position_instead_of_keeping_stale_weights():
    sig = np.tile(np.arange(20, dtype=float), (9, 1))
    sig[3:] = np.nan
    ret = np.zeros_like(sig)
    ret[4:, -2:] = 0.1
    out = portfolio.long_short(sig, ret, hold=3, cost_bps=15)
    assert out["gross"][4] == 0
    assert out["net"][4] == pytest.approx(-0.003)
    assert np.isnan(out["net"][5:]).all()


def test_breakeven_aligns_turnover_and_realised_return():
    gross = np.array([np.nan, .01, .01, np.nan, np.nan])
    turnover = np.array([1., 0., np.nan, np.nan, np.nan])
    # 1% per active row, average one unit of traded gross weight.
    assert portfolio.breakeven_cost_bps(gross, turnover) == pytest.approx(100)


def test_ic_rejects_window_shorter_than_holding_period(tmp_path):
    p = synth.make_market(n_assets=30, n_days=80, n_noise=1)
    d = Desk(p, TrialLog(tmp_path))
    out = d._ic(p.get("quality"), 5, 10, 14)
    assert np.isnan(out).all()
    out = d._ic(p.get("quality"), 4, 10, 14)
    assert np.isnan(out).all()


def test_thresholdout_exhaustion_never_returns_development_value():
    t = Thresholdout(budget=0)
    q = t.query(.05, -.05)
    assert q == {"value": None, "overfit_flag": False, "budget_left": 0, "exhausted": True}


def test_thresholdout_restart_preserves_budget_and_random_stream():
    original = Thresholdout(budget=2, seed=3)
    first = original.query(0.1, -0.5)
    assert first["overfit_flag"] and first["budget_left"] == 1
    restored = Thresholdout(budget=2, seed=3)
    restored.restore([{"answer": first["value"], "overfit_flag": first["overfit_flag"]}])
    second = original.query(0.1, -0.5)
    assert restored.query(0.1, -0.5) == second
    assert original.query(.1, -.5) == restored.query(.1, -.5)
    assert restored.query(.1, -.5)["exhausted"]


def test_exhausted_validation_stops_candidate_and_is_logged(tmp_path):
    p = synth.make_market(n_assets=120, n_days=500, n_noise=1,
                          planted={"quality": .25}, momentum_ic=0)
    d = Desk(p, TrialLog(tmp_path), config=Config(cost_bps=0))
    d.tho.budget = 0
    v = d.submit(card("strong", "cs_rank(quality)", field="quality", hold=1))
    assert v["died_at"] == 8, v["checks"]
    assert not v["survived"]
    assert v["validation"]["exhausted"]
    assert d.log.entries(kind="validation")[-1]["budget_left"] == 0
    assert d.log.entries(kind="validation")[-1]["answer"] is None
    M = d.log.returns_matrix()
    assert np.isnan(M[d.w.valid_start:]).all()


def test_desk_restarts_with_previously_consumed_budget(tmp_path):
    p = synth.make_market(n_assets=30, n_days=80, n_noise=1)
    log = TrialLog(tmp_path)
    for _ in range(200):
        log.write({"kind": "validation", "campaign": "old",
                   "answer": -.05, "overfit_flag": True})
    d = Desk(p, log)
    assert d.tho.budget == 0
    assert d.tho.query(.05, -.05)["exhausted"]


def test_graveyard_redacts_post_cutoff_failure(tmp_path):
    from alphadesk.mcp_server import Server
    from alphadesk.workspace import Workspace
    p = synth.make_market(n_assets=30, n_days=80, n_noise=1)
    d = Desk(p, TrialLog(tmp_path / "trials"))
    d.log.write({"kind": "verdict", "campaign": "c001", "card": "x",
                 "died_at": 11, "summary": "died at 11: IC -0.2"})
    server = Server(str(tmp_path))
    server._desk = Workspace(tmp_path, {}, p, d)
    rows = server.t_graveyard({})
    assert rows[0]["why"] == "post-cutoff window: fail"
