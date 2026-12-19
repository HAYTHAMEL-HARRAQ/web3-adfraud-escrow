"""Synthetic Web3 ad ecosystem with injected fraud.

The simulator produces the same four tables the on-chain pipeline reconstructs from
Sepolia (or a local chain):

* ``funding``  - first ETH transfers into wallets (funder, wallet, ts, amount)
* ``events``   - impressions, clicks and conversions (ts, wallet, publisher, campaign, kind)
* ``claims``   - reward claims submitted to the escrow (claim_id, wallet, campaign, publisher, ts)
* ``wallets``  - ground truth (wallet, label, fraud_type, ring)

Time is in seconds relative to campaign start. Campaigns run for ``horizon_h`` hours and
claims open for the last ``claim_window_h`` hours. Honest wallets exist up to 14 days
before the campaign; fraud wallets are usually created just before they start working.

Fraud patterns
--------------
click_farm      many wallets run by a few people on a colluding publisher: high CTR, work in
                shifts, funded together by one private wallet with near-identical amounts.
bot             a handful of scripted wallets firing events on a fixed timer, with
                click-to-conversion delays of a few seconds.
sybil_airdrop   large wallet clusters funded through a peeling chain, each wallet running the
                exact same quest script one after another, then claiming every campaign.
stealth_sybil   a harder Sybil ring: funded through exchange withdrawals spread over days,
                human-like random delays, but still young wallets that only do the quest path.

Honest confounders (to keep the evaluation honest)
--------------------------------------------------
* exchange hot wallets fund thousands of honest wallets, so "shared funder" alone means little;
* families / multi-wallet users funded by one personal wallet;
* influencer bursts: hundreds of new honest wallets arriving on one publisher within an hour;
* power users with many sessions and a high CTR.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

HOUR = 3600.0
DAY = 24 * HOUR

IMPRESSION, CLICK, CONVERSION = 0, 1, 2


@dataclass
class WorldConfig:
    seed: int = 0
    n_honest: int = 3000
    n_campaigns: int = 6
    n_publishers: int = 30
    n_fraud_publishers: int = 4
    n_exchanges: int = 5
    horizon_h: float = 72.0
    claim_window_h: float = 24.0
    honest_claim_prob: float = 0.75
    # number of rings of each type
    rings: dict = field(
        default_factory=lambda: {"click_farm": 2, "bot": 2, "sybil_airdrop": 2, "stealth_sybil": 1}
    )
    # 0 = textbook fraud, 1 = fraudsters work harder to look human
    stealth: float = 0.0
    influencer_bursts: int = 2
    # share of claims whose ground-truth label is wrong (imperfect manual review)
    label_noise: float = 0.01


@dataclass
class World:
    config: WorldConfig
    funding: pd.DataFrame
    events: pd.DataFrame
    claims: pd.DataFrame
    wallets: pd.DataFrame
    publishers: pd.DataFrame

    def summary(self) -> dict:
        c = self.claims
        return {
            "wallets": len(self.wallets),
            "fraud_wallets": int(self.wallets.label.sum()),
            "events": len(self.events),
            "claims": len(c),
            "fraud_claims": int(c.label.sum()),
            "fraud_claim_rate": round(float(c.label.mean()), 3) if len(c) else 0.0,
        }


class _Builder:
    def __init__(self, cfg: WorldConfig):
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)
        self.T = cfg.horizon_h * HOUR
        self.claim_open = (cfg.horizon_h - cfg.claim_window_h) * HOUR
        self.funding: list[tuple] = []
        self.events: list[tuple] = []
        self.claims: list[tuple] = []
        self.wallets: list[tuple] = []
        self._wid = 0
        self._fid = 0
        n_honest_pubs = cfg.n_publishers - cfg.n_fraud_publishers
        self.honest_pubs = [f"pub{i:03d}" for i in range(n_honest_pubs)]
        self.fraud_pubs = [f"pub{i:03d}" for i in range(n_honest_pubs, cfg.n_publishers)]
        zipf = 1.0 / np.arange(1, n_honest_pubs + 1) ** 1.1
        self.pub_pop = zipf / zipf.sum()
        self.campaigns = np.arange(1, cfg.n_campaigns + 1)
        self.exchanges = [self._new_funder("exchange") for _ in range(cfg.n_exchanges)]
        ex_w = 1.0 / np.arange(1, cfg.n_exchanges + 1)
        self.exchange_pop = ex_w / ex_w.sum()

    # ---------------------------------------------------------------- helpers
    def _ring_stealth(self) -> float:
        """Each ring is a little more or less careful than the world average."""
        return float(np.clip(self.cfg.stealth + self.rng.normal(0, 0.2), 0.0, 1.0))

    def _new_wallet(self) -> str:
        self._wid += 1
        return f"w{self._wid:06d}"

    def _new_funder(self, kind: str) -> str:
        self._fid += 1
        return f"f{kind[:2]}{self._fid:05d}"

    def _fund(self, funder: str, wallet: str, ts: float, amount: float) -> None:
        self.funding.append((funder, wallet, float(ts), float(amount)))

    def _ev(self, ts: float, wallet: str, pub: str, camp: int, kind: int) -> None:
        if 0.0 <= ts < self.T:
            self.events.append((float(ts), wallet, pub, int(camp), kind))

    def _diurnal_time(self, start: float, end: float, tz: float) -> float:
        """Sample a time in [start, end) weighted by a day/night activity curve."""
        for _ in range(20):
            t = self.rng.uniform(start, end)
            hour = ((t / HOUR) + tz) % 24
            weight = 0.15 + 0.85 * np.exp(-((hour - 20) % 24 - 0) ** 2 / 30) + 0.5 * np.exp(-((hour - 13) ** 2) / 10)
            if self.rng.uniform() < min(weight, 1.0):
                return t
        return self.rng.uniform(start, end)

    def _claim(self, wallet: str, camp: int, pub: str, ts: float, label: int, ftype: str) -> None:
        ts = max(ts, self.claim_open)
        if ts < self.T:
            self.claims.append((wallet, int(camp), pub, float(ts), label, ftype))

    def _claims_from_conversions(self, wallet: str, conv: dict, prob: float, label: int, ftype: str,
                                 delay=None) -> None:
        for camp, (t_conv, pub) in conv.items():
            if self.rng.uniform() < prob:
                if delay is None:
                    ts = self.rng.uniform(max(t_conv, self.claim_open), self.T)
                else:
                    ts = max(t_conv, self.claim_open) + delay()
                self._claim(wallet, camp, pub, ts, label, ftype)

    # ------------------------------------------------------------ honest users
    def honest_wallet(self, fund_time: float, funder: str | None = None, burst_pub: str | None = None,
                      power: bool = False) -> None:
        rng = self.rng
        w = self._new_wallet()
        if funder is None:
            funder = self.exchanges[rng.choice(len(self.exchanges), p=self.exchange_pop)]
        self._fund(funder, w, fund_time, rng.lognormal(np.log(0.08), 0.9))
        tz = rng.normal(0, 4)
        ctr = rng.beta(3, 25) if power else rng.beta(2, 38)
        cvr = rng.beta(3, 8)
        active_start = max(0.0, fund_time)
        n_sessions = rng.poisson(14 if power else rng.lognormal(np.log(3.5), 0.6))
        if burst_pub is not None:
            n_sessions = max(n_sessions, 1)
        conv: dict[int, tuple[float, str]] = {}
        for s in range(n_sessions):
            if burst_pub is not None and s == 0:
                t = fund_time + rng.lognormal(np.log(600), 1.0)
                pubs = [burst_pub]
            else:
                t = self._diurnal_time(active_start, self.T, tz)
                k = rng.integers(1, 4)
                pubs = list(rng.choice(self.honest_pubs, size=k, replace=False, p=self.pub_pop))
                if rng.uniform() < 0.04:
                    pubs.append(rng.choice(self.fraud_pubs))
            for pub in pubs:
                for _ in range(rng.integers(1, 6)):
                    camp = int(rng.choice(self.campaigns))
                    self._ev(t, w, pub, camp, IMPRESSION)
                    if rng.uniform() < ctr:
                        tc = t + rng.lognormal(np.log(6), 0.8)
                        self._ev(tc, w, pub, camp, CLICK)
                        if rng.uniform() < cvr:
                            tv = tc + rng.lognormal(np.log(180), 1.0) + 8
                            self._ev(tv, w, pub, camp, CONVERSION)
                            if tv < self.T and camp not in conv:
                                conv[camp] = (tv, pub)
                    t += rng.lognormal(np.log(25), 0.9)
                t += rng.lognormal(np.log(60), 1.0)
        self.wallets.append((w, 0, "honest", ""))
        self._claims_from_conversions(w, conv, self.cfg.honest_claim_prob, 0, "honest")

    def quest_hunter(self) -> None:
        """A real person farming airdrops: young wallet, goes straight to the quest, claims."""
        rng = self.rng
        w = self._new_wallet()
        ex = self.exchanges[rng.choice(len(self.exchanges), p=self.exchange_pop)]
        fund_t = rng.uniform(-3 * DAY, self.claim_open - 2 * HOUR)
        self._fund(ex, w, fund_t, rng.lognormal(np.log(0.04), 0.7))
        tz = rng.normal(0, 4)
        conv: dict = {}
        camps = rng.choice(self.campaigns, size=int(rng.integers(1, 4)), replace=False)
        for camp in camps:
            t = self._diurnal_time(max(0.0, fund_t), self.claim_open, tz)
            pub = rng.choice(self.honest_pubs[:10])
            for _ in range(int(rng.integers(1, 3))):
                self._ev(t, w, pub, int(camp), IMPRESSION)
                t += rng.lognormal(np.log(15), 0.8)
            if rng.uniform() < 0.8:
                tc = t + rng.lognormal(np.log(5), 0.7)
                self._ev(tc, w, pub, int(camp), CLICK)
                if rng.uniform() < 0.8:
                    tv = tc + rng.lognormal(np.log(70), 0.9) + 5
                    self._ev(tv, w, pub, int(camp), CONVERSION)
                    if tv < self.T:
                        conv[int(camp)] = (tv, pub)
        if rng.uniform() < 0.5:  # some also browse a little
            t = self._diurnal_time(max(0.0, fund_t), self.T, tz)
            pub = rng.choice(self.honest_pubs, p=self.pub_pop)
            for _ in range(int(rng.integers(1, 6))):
                self._ev(t, w, pub, int(rng.choice(self.campaigns)), IMPRESSION)
                t += rng.lognormal(np.log(25), 0.9)
        self.wallets.append((w, 0, "honest", ""))
        self._claims_from_conversions(w, conv, 0.9, 0, "honest")

    def honest_population(self) -> None:
        cfg, rng = self.cfg, self.rng
        n = cfg.n_honest
        n_family = int(0.03 * n)
        n_burst_total = 0
        for b in range(cfg.influencer_bursts):
            size = int(rng.integers(60, 180) * n / 3000)
            t0 = rng.uniform(4 * HOUR, self.T - 30 * HOUR)
            pub = self.honest_pubs[rng.integers(0, 8)]
            for _ in range(size):
                self.honest_wallet(t0 + rng.exponential(1800), burst_pub=pub)
            n_burst_total += size
        # families / multi-wallet users: one personal wallet funds 2-4 wallets
        made = 0
        while made < n_family:
            personal = self._new_funder("personal")
            ex = self.exchanges[rng.choice(len(self.exchanges), p=self.exchange_pop)]
            base_t = rng.uniform(-14 * DAY, -1 * DAY)
            self._fund(ex, personal, base_t - rng.uniform(1, 30) * DAY, rng.lognormal(np.log(0.5), 0.7))
            k = int(rng.integers(2, 5))
            same_moment = rng.uniform() < 0.3
            for _ in range(k):
                t = base_t + (rng.uniform(0, 600) if same_moment else rng.uniform(0, 10 * DAY))
                self.honest_wallet(min(t, self.T - HOUR), funder=personal)
            made += k
        rest = n - n_burst_total - made
        n_hunters = int(0.12 * rest)
        for _ in range(n_hunters):
            self.quest_hunter()
        rest -= n_hunters
        for _ in range(max(rest, 0)):
            new_user = rng.uniform() < 0.15
            t = rng.uniform(-1 * DAY, self.T - 12 * HOUR) if new_user else rng.uniform(-14 * DAY, -1 * DAY)
            self.honest_wallet(t, power=rng.uniform() < 0.03)

    # ------------------------------------------------------------ fraud rings
    def _ring_funding(self, size: int, start: float, ring: str, mode: str, s: float = 0.0) -> list[str]:
        """Create ``size`` wallets and their funding transfers. Returns wallet ids."""
        rng = self.rng
        if mode != "exchange" and rng.uniform() < 0.5 * s:
            mode = "exchange"  # careful operators launder funding through an exchange
        wallets = [self._new_wallet() for _ in range(size)]
        if mode == "exchange":  # withdrawals spread over days, random amounts
            for w in wallets:
                ex = self.exchanges[rng.choice(len(self.exchanges), p=self.exchange_pop)]
                self._fund(ex, w, start - rng.uniform(0, 3 * DAY), rng.lognormal(np.log(0.05), 0.6))
            return wallets
        root = self._new_funder("root")
        ex = self.exchanges[rng.integers(0, len(self.exchanges))]
        self._fund(ex, root, start - rng.uniform(2, 20) * DAY, rng.uniform(5, 20))
        base_amount = rng.choice([0.01, 0.02, 0.025, 0.05])
        amount_noise = 0.01 + 0.25 * s
        spread = (0.5 + 10 * s) * HOUR
        if mode == "peel":  # root -> intermediates -> wallets
            n_mid = max(2, size // int(rng.integers(10, 25)))
            mids = [self._new_funder("mid") for _ in range(n_mid)]
            t = start - rng.uniform(3, 12) * HOUR
            for m in mids:
                self._fund(root, m, t, base_amount * size / n_mid * 1.1)
                t += rng.uniform(60, 600)
            for i, w in enumerate(wallets):
                m = mids[i % n_mid]
                t += rng.uniform(20, 120) + rng.uniform(0, spread / size)
                self._fund(m, w, t, base_amount * (1 + rng.normal(0, amount_noise)))
        else:  # direct: root funds every wallet in one sitting
            t = start - rng.uniform(1, 8) * HOUR
            for w in wallets:
                t += rng.uniform(15, 90) + rng.uniform(0, spread / size)
                self._fund(root, w, t, base_amount * (1 + rng.normal(0, amount_noise)))
        return wallets

    def click_farm(self, ring: str) -> None:
        rng, s = self.rng, self._ring_stealth()
        size = int(rng.integers(20, 50))
        start = rng.uniform(0, 12 * HOUR)
        wallets = self._ring_funding(size, start, ring, "direct", s)
        pub_main = rng.choice(self.fraud_pubs)
        shift_start = rng.uniform(0, 16)  # local hour when the shift starts
        ctr = rng.uniform(0.25, 0.5) * (1 - 0.6 * s)
        cvr = rng.uniform(0.3, 0.6)
        camps = rng.choice(self.campaigns, size=int(rng.integers(2, 5)), replace=False)
        for w in wallets:
            conv: dict = {}
            for day in range(int(self.cfg.horizon_h // 24)):
                shift0 = day * DAY + shift_start * HOUR
                if shift0 + 8 * HOUR <= start:
                    continue
                for _ in range(int(rng.integers(2, 6))):
                    t = rng.uniform(max(shift0, start), shift0 + 8 * HOUR)
                    pubs = [pub_main] if rng.uniform() > 0.2 + 0.5 * s else [rng.choice(self.honest_pubs, p=self.pub_pop)]
                    for pub in pubs:
                        for _ in range(rng.integers(3, 10)):
                            camp = int(rng.choice(camps))
                            self._ev(t, w, pub, camp, IMPRESSION)
                            if rng.uniform() < ctr:
                                tc = t + rng.lognormal(np.log(3), 0.5)
                                self._ev(tc, w, pub, camp, CLICK)
                                if rng.uniform() < cvr:
                                    tv = tc + rng.lognormal(np.log(40 + 100 * s), 0.6)
                                    self._ev(tv, w, pub, camp, CONVERSION)
                                    if tv < self.T and camp not in conv:
                                        conv[camp] = (tv, pub)
                            t += rng.lognormal(np.log(12), 0.5)
            self.wallets.append((w, 1, "click_farm", ring))
            self._claims_from_conversions(w, conv, 0.95, 1, "click_farm")

    def bot(self, ring: str) -> None:
        rng, s = self.rng, self._ring_stealth()
        size = int(rng.integers(4, 10))
        start = rng.uniform(0, 30 * HOUR)
        wallets = self._ring_funding(size, start, ring, "direct", s)
        pub = rng.choice(self.fraud_pubs)
        interval = rng.uniform(20, 90)
        jitter = interval * (0.03 + 0.4 * s)
        camps = rng.choice(self.campaigns, size=int(rng.integers(2, 6)), replace=False)
        for w in wallets:
            conv: dict = {}
            t = start + rng.uniform(0, 600)
            end = min(self.T, t + rng.uniform(6, 30) * HOUR)
            i = 0
            while t < end:
                camp = int(camps[i % len(camps)])
                self._ev(t, w, pub, camp, IMPRESSION)
                if i % 3 == 0:
                    tc = t + rng.uniform(0.5, 1.5)
                    self._ev(tc, w, pub, camp, CLICK)
                    if i % 6 == 0:
                        tv = tc + rng.uniform(1, 4) + 30 * s * rng.uniform()
                        self._ev(tv, w, pub, camp, CONVERSION)
                        if tv < self.T and camp not in conv:
                            conv[camp] = (tv, pub)
                t += interval + rng.normal(0, jitter)
                i += 1
            self.wallets.append((w, 1, "bot", ring))
            self._claims_from_conversions(w, conv, 1.0, 1, "bot", delay=lambda: rng.uniform(1, 30))

    def sybil(self, ring: str, stealth_ring: bool = False) -> None:
        rng = self.rng
        s = max(self._ring_stealth(), 0.8 if stealth_ring else 0.0)
        size = int(rng.integers(15, 40) if stealth_ring else rng.integers(25, 60))
        start = rng.uniform(2 * HOUR, self.claim_open - 6 * HOUR)
        mode = "exchange" if stealth_ring else "peel"
        wallets = self._ring_funding(size, start, ring, mode, 0.0 if stealth_ring else s)
        camps = rng.choice(self.campaigns, size=int(rng.integers(1, 4)), replace=False)
        quest_pubs = list(rng.choice(self.honest_pubs[:10], size=2, replace=False))
        order = list(wallets)
        for camp in camps:
            rng.shuffle(order)
            pub = quest_pubs[int(rng.integers(0, 2))] if stealth_ring else quest_pubs[0]
            t = start + rng.uniform(0, 6 * HOUR)
            for w in order:
                if stealth_ring:
                    t_w = start + rng.uniform(0, (self.claim_open - start) * 0.9)
                    n_imp = int(rng.integers(1, 4))
                else:
                    t_w = t
                    t += rng.uniform(20, 60) * (1 + 3 * s)
                    n_imp = 1
                tt = t_w
                for _ in range(n_imp):
                    self._ev(tt, w, pub, int(camp), IMPRESSION)
                    tt += rng.lognormal(np.log(20), 0.8) if stealth_ring else rng.uniform(1, 2)
                tc = tt + (rng.lognormal(np.log(6), 0.8) if stealth_ring else rng.uniform(3, 6))
                self._ev(tc, w, pub, int(camp), CLICK)
                tv = tc + (rng.lognormal(np.log(150), 0.9) + 8 if stealth_ring else rng.uniform(8, 15))
                self._ev(tv, w, pub, int(camp), CONVERSION)
                if tv < self.T:
                    if stealth_ring:
                        cts = rng.uniform(max(tv, self.claim_open), self.T)
                    else:
                        cts = max(tv, self.claim_open) + rng.uniform(5, 40)
                    if rng.uniform() < 0.95:
                        self._claim(w, int(camp), pub, cts, 1, "stealth_sybil" if stealth_ring else "sybil_airdrop")
        for w in wallets:
            if rng.uniform() < s:  # decoy browsing so the wallet looks like a real user
                tz = rng.normal(0, 4)
                for _ in range(int(rng.integers(1, 4))):
                    t = self._diurnal_time(start, self.T, tz)
                    pub = rng.choice(self.honest_pubs, p=self.pub_pop)
                    for _ in range(int(rng.integers(1, 5))):
                        self._ev(t, w, pub, int(rng.choice(self.campaigns)), IMPRESSION)
                        t += rng.lognormal(np.log(25), 0.9)
            self.wallets.append((w, 1, "stealth_sybil" if stealth_ring else "sybil_airdrop", ring))

    def build(self) -> World:
        self.honest_population()
        r = 0
        for kind, n in self.cfg.rings.items():
            for _ in range(n):
                r += 1
                ring = f"ring{r:02d}"
                if kind == "click_farm":
                    self.click_farm(ring)
                elif kind == "bot":
                    self.bot(ring)
                elif kind == "sybil_airdrop":
                    self.sybil(ring)
                elif kind == "stealth_sybil":
                    self.sybil(ring, stealth_ring=True)
                else:
                    raise ValueError(f"unknown ring type {kind}")
        funding = pd.DataFrame(self.funding, columns=["funder", "wallet", "ts", "amount"])
        funding = funding.sort_values("ts", kind="stable").drop_duplicates("wallet").reset_index(drop=True)
        events = pd.DataFrame(self.events, columns=["ts", "wallet", "publisher", "campaign", "kind"])
        events = events.sort_values("ts", kind="stable").reset_index(drop=True)
        claims = pd.DataFrame(self.claims, columns=["wallet", "campaign", "publisher", "ts", "label", "fraud_type"])
        claims = claims.sort_values("ts", kind="stable").reset_index(drop=True)
        claims.insert(0, "claim_id", np.arange(1, len(claims) + 1))
        flip = self.rng.uniform(size=len(claims)) < self.cfg.label_noise
        claims["label_noisy"] = np.where(flip, 1 - claims.label, claims.label)
        wallets = pd.DataFrame(self.wallets, columns=["wallet", "label", "fraud_type", "ring"])
        publishers = pd.DataFrame(
            {"publisher": self.honest_pubs + self.fraud_pubs,
             "colluding": [0] * len(self.honest_pubs) + [1] * len(self.fraud_pubs)}
        )
        return World(self.cfg, funding, events, claims, wallets, publishers)


def simulate(config: WorldConfig | None = None, **overrides) -> World:
    cfg = config or WorldConfig()
    for k, v in overrides.items():
        setattr(cfg, k, v)
    return _Builder(cfg).build()


if __name__ == "__main__":
    import json
    import time

    t0 = time.time()
    w = simulate(WorldConfig(seed=1))
    print(json.dumps(w.summary(), indent=2), f"{time.time() - t0:.1f}s")
    print(w.claims.fraud_type.value_counts())
