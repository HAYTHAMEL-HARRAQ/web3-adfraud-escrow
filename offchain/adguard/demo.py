"""End-to-end local demo: play a simulated ad world on a local chain, live.

    npx hardhat node                                  # terminal 1 (in contracts/)
    npx hardhat run scripts/deploy.js --network localhost
    python -m adguard.demo                            # terminal 2 (in offchain/)
    python -m adguard.dashboard                       # terminal 3, open http://127.0.0.1:8000

What happens, in chain-time order:
1. the owner funds the exchange hot wallets and publishers register on the AdEventRegistry;
2. the advertiser creates the campaigns on FraudAwareEscrow, with the model's thresholds;
3. every funding transfer of the simulated world is replayed as a real ETH transfer;
4. the reporter batches impressions, clicks and conversions into AdEventRegistry;
5. wallets submit their own claims; the oracle scores them as they arrive and settles;
6. the advertiser reviews challenged claims (a stand-in for a human review queue);
7. after the challenge window, the keeper finalizes undisputed claims.

Chain time is fast-forwarded with ``evm_setNextBlockTimestamp`` so a 3-day campaign plays in
a few minutes. Only works against a local Hardhat node.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict

import numpy as np
from eth_account import Account
from web3 import Web3

from .chain import ROOT, Deployment, connect
from .oracle import HARDHAT_KEYS, Oracle, TxSender
from .scoring import RiskScorer
from .simulate import HOUR, WorldConfig, simulate

DEMO = WorldConfig(seed=7, n_honest=1000, n_exchanges=3, n_publishers=20, n_fraud_publishers=3, stealth=0.3,
                   rings={"click_farm": 1, "bot": 1, "sybil_airdrop": 1, "stealth_sybil": 1}, influencer_bursts=1)
REWARD = Web3.to_wei(0.005, "ether")
CHALLENGE_WINDOW = 6 * 3600
BATCH = 400
GWEI = 10**9


def derive_key(tag: str, seed: int) -> str:
    return "0x" + Web3.keccak(text=f"adguard-demo/{seed}/{tag}").hex().removeprefix("0x")


class Clock:
    def __init__(self, w3):
        self.w3 = w3
        self.now = w3.eth.get_block("latest")["timestamp"]

    def set(self, ts: float) -> int:
        target = max(int(ts), self.now + 1)
        self.w3.provider.make_request("evm_setNextBlockTimestamp", [target])
        self.now = target
        return target


def run(oracle_every_h: float = 0.5, review_prob: float = 0.8, seed: int | None = None) -> dict:
    w3 = connect()
    if w3.eth.chain_id != 31337:
        raise SystemExit("la démo ne fonctionne que sur un nœud Hardhat local (chain id 31337)")
    dep = Deployment.load("localhost")
    registry, escrow = dep.contracts(w3)
    scorer = RiskScorer()
    cfg = DEMO
    if seed is not None:
        cfg.seed = seed
    world = simulate(cfg)
    print("monde simulé :", world.summary())

    owner, reporter = TxSender(w3, HARDHAT_KEYS["owner"]), TxSender(w3, HARDHAT_KEYS["reporter"])
    advertiser = TxSender(w3, HARDHAT_KEYS["advertiser"])
    clock = Clock(w3)

    # ---- addresses for every simulated actor
    actors = set(world.funding.funder) | set(world.funding.wallet) | set(world.publishers.publisher)
    keys = {a: derive_key(a, cfg.seed) for a in actors}
    addr = {a: Account.from_key(k).address for a, k in keys.items()}
    senders: dict[str, TxSender] = {}

    def sender(actor: str) -> TxSender:
        if actor not in senders:
            senders[actor] = TxSender(w3, keys[actor])
        return senders[actor]

    # map simulation time onto chain time, starting just after "now"
    t_min = float(world.funding.ts.min())
    base = clock.now + 600 - t_min

    def chain_ts(t: float) -> float:
        return base + t

    # ---- 1. bootstrap: exchanges and publishers
    out_total = world.funding.groupby("funder").amount.sum()
    exchanges = [f for f in out_total.index if f not in set(world.funding.wallet)]
    clock.set(base + t_min - 300)
    for ex in exchanges:
        owner.send(to=addr[ex], value=Web3.to_wei(float(out_total[ex]) * 3 + 50, "ether"))
    for pub in world.publishers.publisher:
        clock.set(clock.now + 1)
        owner.send(to=addr[pub], value=Web3.to_wei(0.05, "ether"))
        clock.set(clock.now + 1)
        sender(pub).send(registry.functions.registerPublisher(f"demo://{pub}"), gas=120_000)

    # ---- 2. campaigns
    camp_claims = world.claims.groupby("campaign").size()
    for cid in range(1, cfg.n_campaigns + 1):
        budget = REWARD * (int(camp_claims.get(cid, 0)) + 20)
        clock.set(clock.now + 1)
        advertiser.send(escrow.functions.createCampaign(REWARD, scorer.approve_below, scorer.block_at_or_above,
                                                        CHALLENGE_WINDOW), value=budget, gas=300_000)
    print(f"campagnes créées : approbation < {scorer.approve_below} pb, blocage >= {scorer.block_at_or_above} pb, "
          f"période de contestation {CHALLENGE_WINDOW // 3600} h")

    # ---- 3-5. replay the world in time order
    actions = []
    for r in world.funding.itertuples(index=False):
        actions.append((r.ts, 0, "fund", r))
    for r in world.claims.itertuples(index=False):
        actions.append((r.ts, 1, "claim", r))
    horizon = cfg.horizon_h * HOUR
    t = 0.0
    while t <= horizon:
        actions.append((t, 2, "tick", None))
        t += oracle_every_h * HOUR
    actions.sort(key=lambda a: (a[0], a[1]))

    ev = world.events
    ev_ts = ev.ts.to_numpy()
    ev_rows = list(ev.itertuples(index=False))
    next_ev = 0

    def flush(until: float) -> None:
        nonlocal next_ev
        j = int(np.searchsorted(ev_ts, until, side="right"))
        while next_ev < j:
            chunk = ev_rows[next_ev:min(j, next_ev + BATCH)]
            items = [(int(e.campaign), addr[e.publisher], addr[e.wallet], int(e.kind), int(chain_ts(e.ts)))
                     for e in chunk]
            clock.set(max(chain_ts(chunk[-1].ts), clock.now + 1))
            reporter.send(registry.functions.logEvents(items), gas=60_000 + 16_000 * len(items))
            next_ev += len(chunk)

    oracle = Oracle(w3, dep, scorer, HARDHAT_KEYS["oracle"], HARDHAT_KEYS["oracle"], verbose=False)
    truth = world.wallets.set_index("wallet")
    inv = {v.lower(): k for k, v in addr.items()}
    rng = np.random.default_rng(cfg.seed)
    disputed = 0

    def review() -> None:
        """The advertiser looks at newly challenged claims inside their window. Here the
        reviewer knows the simulation's ground truth and catches fraud with ``review_prob``;
        it never disputes an honest claim."""
        nonlocal disputed
        for cid, entry in oracle.state["claims"].items():
            if entry.get("status") != "challenged" or entry.get("reviewed"):
                continue
            entry["reviewed"] = True
            if truth.loc[inv[entry["wallet"]], "label"] == 1 and rng.uniform() < review_prob:
                clock.set(clock.now + 30)
                advertiser.send(escrow.functions.disputeClaim(int(cid)), gas=150_000, wait=True)
                entry["disputed"] = True
                entry["status"] = "rejected"
                disputed += 1

    extra = defaultdict(float)  # funders need enough ETH for what they send on
    funder_set = set(out_total.index)
    sent_claims, failed = 0, 0
    t0 = time.time()
    for ts, _, kind, r in actions:
        if kind == "fund":
            if r.wallet in exchanges:
                continue
            amount = float(r.amount)
            if r.wallet in funder_set:
                amount = max(amount, float(out_total[r.wallet]) * 1.05 + 0.05)
            clock.set(chain_ts(ts))
            sender(r.funder).send(to=addr[r.wallet], value=Web3.to_wei(round(amount, 6), "ether"))
        elif kind == "claim":
            flush(ts)
            clock.set(chain_ts(ts))
            try:
                sender(r.wallet).send(escrow.functions.submitClaim(int(r.campaign), addr[r.publisher]),
                                      gas=250_000, wait=True)
                sent_claims += 1
            except Exception:  # e.g. the conversion landed after the horizon
                failed += 1
                sender(r.wallet).nonce = w3.eth.get_transaction_count(addr[r.wallet])
        else:
            flush(ts)
            clock.set(chain_ts(ts))
            w3.provider.make_request("evm_mine", [])
            res = oracle.tick()
            review()
            hrs = ts / HOUR
            if res["scored"] or int(hrs) % 6 == 0 and abs(hrs - round(hrs)) < 1e-9:
                print(f"  t+{hrs:5.1f} h  demandes envoyées {sent_claims:4d}  notées à ce passage {res['scored']:3d}"
                      f"  ({time.time() - t0:.0f}s)", flush=True)
    flush(horizon)

    # ---- 6. last claims get scored and reviewed
    clock.set(clock.now + 60)
    w3.provider.make_request("evm_mine", [])
    oracle.tick()
    review()
    print(f"l'annonceur a contesté {disputed} demandes en période de contestation après revue")

    # ---- 7. keeper finalizes the rest once the window has passed
    clock.set(clock.now + CHALLENGE_WINDOW + 60)
    w3.provider.make_request("evm_mine", [])
    res = oracle.tick()
    print(f"le keeper a finalisé {res['finalized']} demandes non contestées")

    # ---- ground truth for the dashboard (simulation labels, never seen by the oracle)
    labels = {addr[w].lower(): {"label": int(r.label), "fraud_type": r.fraud_type, "sim_id": w}
              for w, r in truth.iterrows()}
    pubs = {addr[p].lower(): {"sim_id": p, "colluding": int(c)} for p, c in
            zip(world.publishers.publisher, world.publishers.colluding)}
    funders = {addr[f].lower(): f for f in funder_set}
    (ROOT / "state").mkdir(exist_ok=True)
    (ROOT / "state" / "demo_truth.json").write_text(json.dumps(
        {"wallets": labels, "publishers": pubs, "funders": funders, "summary": world.summary(),
         "failed_claims": failed}, indent=1))
    oracle.save()
    return summarize(oracle.state, labels)


def summarize(state: dict, labels: dict) -> dict:
    rows = defaultdict(lambda: defaultdict(int))
    for e in state["claims"].values():
        t = labels.get(e["wallet"], {}).get("fraud_type", "unknown")
        final = "disputed" if e.get("disputed") else e.get("status")
        rows[t][final] += 1
    print("\nstatut final par type réel (vérité du simulateur) :")
    for t, d in rows.items():
        print(f"  {t:14s} " + "  ".join(f"{k}={v}" for k, v in sorted(d.items())))
    return {k: dict(v) for k, v in rows.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--oracle-every-h", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=None)
    a = ap.parse_args()
    t = time.time()
    run(a.oracle_every_h, seed=a.seed)
    print(f"démo terminée en {time.time() - t:.0f} s")


if __name__ == "__main__":
    main()
