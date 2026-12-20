import numpy as np
import pandas as pd
import pytest
from eth_account import Account
from eth_account.messages import encode_typed_data

from adguard.chain import model_version_bytes32, sign_risk
from adguard.features import ALL_FEATURES, FeatureBuilder
from adguard.model import choose_thresholds, decisions
from adguard.scoring import RiskScorer, explain
from adguard.simulate import HOUR, WorldConfig, simulate

SMALL = dict(n_honest=400, rings={"click_farm": 1, "bot": 1, "sybil_airdrop": 1, "stealth_sybil": 1})


@pytest.fixture(scope="module")
def world():
    return simulate(WorldConfig(seed=11, **SMALL))


def test_simulation_is_deterministic():
    a = simulate(WorldConfig(seed=3, **SMALL))
    b = simulate(WorldConfig(seed=3, **SMALL))
    pd.testing.assert_frame_equal(a.events, b.events)
    pd.testing.assert_frame_equal(a.claims, b.claims)


def test_world_shape(world):
    cfg = world.config
    assert set(world.claims.fraud_type) >= {"honest", "click_farm", "sybil_airdrop"}
    assert world.claims.ts.min() >= (cfg.horizon_h - cfg.claim_window_h) * HOUR
    assert world.claims.ts.max() < cfg.horizon_h * HOUR
    assert world.events.kind.isin([0, 1, 2]).all()
    assert world.funding.wallet.is_unique
    # every claimant converted on that campaign before claiming
    conv = world.events[world.events.kind == 2].groupby(["wallet", "campaign"]).ts.min()
    first_conv = world.claims.apply(lambda r: conv.get((r.wallet, r.campaign), np.inf), axis=1)
    assert (first_conv <= world.claims.ts).all()


def test_features_do_not_look_into_the_future(world):
    claim = world.claims.iloc[len(world.claims) // 2]
    fb = FeatureBuilder(world.events, world.funding, world.claims)
    before = fb.claim_features(claim.wallet, claim.campaign, claim.publisher, claim.ts)
    # add a burst of later activity by the same wallet and its publisher
    later = pd.DataFrame({"ts": claim.ts + np.arange(1, 200), "wallet": claim.wallet,
                          "publisher": claim.publisher, "campaign": claim.campaign, "kind": 1})
    later_funding = pd.DataFrame({"funder": "fx", "wallet": [f"new{i}" for i in range(50)],
                                  "ts": claim.ts + 10.0, "amount": 0.02})
    fb2 = FeatureBuilder(pd.concat([world.events, later]), pd.concat([world.funding, later_funding]), world.claims)
    after = fb2.claim_features(claim.wallet, claim.campaign, claim.publisher, claim.ts)
    for k in ALL_FEATURES:
        assert (np.isnan(before[k]) and np.isnan(after[k])) or before[k] == pytest.approx(after[k]), k


def test_feature_matrix(world):
    X = FeatureBuilder(world.events, world.funding, world.claims).build(world.claims.head(80))
    assert list(X.columns) == ALL_FEATURES
    assert len(X) == 80


def test_signature_matches_ethers_and_contract_digest():
    key = "0x59c6995e998f97a5a0044966f0945389dc9e86dae88c7a8412f4603b6b78690d"  # public Hardhat dev key #1
    escrow = "0xe7f1725E7734CE288F8367e1Bb143E90bb3F0512"
    mv = model_version_bytes32("gbm-v1")
    sig = sign_risk(key, escrow, 31337, 7, 4242, mv, 1_900_000_000)
    # reference values produced with ethers v6 TypedDataEncoder / Wallet.signTypedData
    assert "0x" + sig.hex().removeprefix("0x") == (
        "0x6fcf7e80bb586cbfe164a4fd4600f0dee72b4c248175e8918126c1e5c1b87634"
        "542b1616c1f3144433fe3f514eb6558e1e37fcdc162b73b2721f8142fc64a1731c")
    assert Account.from_key(key).address == "0x70997970C51812dc3A010C7d01b50e0d17dc79C8"


def test_thresholds_and_decisions():
    rng = np.random.default_rng(0)
    y = np.r_[np.zeros(900), np.ones(100)].astype(int)
    p = np.r_[rng.beta(2, 8, 900), rng.beta(6, 2, 100)]
    ta, tb = choose_thresholds(y, p)
    assert 0 <= ta <= tb <= 1
    assert (p[y == 1] < ta).mean() <= 0.03
    assert y[p >= tb].mean() >= 0.99
    assert ta < tb  # overlapping classes leave a challenge band
    d = decisions(np.array([ta - 1e-9, (ta + tb) / 2, tb]), ta, tb)
    assert list(d) == ["approve", "challenge", "block"]


def test_explain_reads_like_plain_french():
    reasons = explain({"signature_dup_log": np.log1p(30), "c2v_min_log": np.log1p(1.5), "ctr": 0.6,
                       "n_impr_log": 4.0, "wallet_age_h": 3.0})
    assert reasons[0] == "même script d'action que 30 autres portefeuilles"
    assert any("1,5 s après le clic" in r for r in reasons)
    assert explain({}) == []


def test_scorer_ranks_fraud_above_honest(world):
    scorer = RiskScorer()
    fb = FeatureBuilder(world.events, world.funding, world.claims)
    X = fb.build(world.claims)
    p = scorer.probability(X)
    y = world.claims.label.to_numpy()
    assert p[y == 1].mean() > p[y == 0].mean() + 0.5
    assert 0 < scorer.approve_below < scorer.block_at_or_above <= 10_000
