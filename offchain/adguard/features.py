"""Structural and temporal features of the ad interaction graph.

The graph has four node types (wallets, publishers, campaigns, funders) and two edge
families: interaction edges (wallet -> publisher/campaign, typed and timestamped) and
funding edges (funder -> wallet, timestamped with an amount).

Every feature is computed *as of* the moment a claim is scored, so training never sees
the future:

* the claimant's own behaviour uses all of its events up to the claim timestamp;
* population-level context (publisher statistics, the funding graph, peers' timing and
  action scripts) comes from a snapshot refreshed every ``snapshot_every`` seconds, taken
  at or before the claim. That mirrors a production service that refreshes aggregates on
  a schedule and scores claims in real time against the latest snapshot.

Input tables use the column names produced by :mod:`adguard.simulate` and by the on-chain
indexer in :mod:`adguard.chain`: ``ts`` is in seconds, ``kind`` is 0/1/2 for
impression/click/conversion.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import networkx as nx
import numpy as np
import pandas as pd

IMPRESSION, CLICK, CONVERSION = 0, 1, 2

BEHAVIOUR_FEATURES = [
    "n_impr_log", "n_click_log", "n_conv_log", "ctr", "cvr",
    "n_publishers", "n_campaigns", "active_span_h", "iet_cv", "iet_med_log",
    "c2v_min_log", "c2v_med_log", "hour_entropy", "burst_60s_share",
    "events_per_active_h", "conv_to_claim_log",
]
FUNDING_FEATURES = [
    "wallet_age_h", "fund_to_first_event_h", "funder_degree_log", "funder_is_hub",
    "sibling_burst_log", "sibling_amount_cv", "funding_depth", "fund_amount_log",
]
GRAPH_FEATURES = [
    "comp_size_log", "comp_claims_campaign_log", "sync_frac", "sync_mean_log",
    "signature_dup_log",
    "pub_ctr", "pub_cvr", "pub_new_wallet_share", "pub_top10_share", "pub_wallets_log",
]
ALL_FEATURES = BEHAVIOUR_FEATURES + FUNDING_FEATURES + GRAPH_FEATURES

SYNC_WINDOW_S = 2.0
SIBLING_WINDOW_S = 3 * 3600.0


def _signature(kinds: np.ndarray, ts: np.ndarray) -> tuple:
    """Action script of a wallet on one campaign: kinds plus log2-bucketed gaps."""
    gaps = np.diff(ts)
    buckets = np.floor(np.log2(np.maximum(gaps, 0.5))).astype(int)
    return tuple(kinds.tolist()) + tuple(buckets.tolist())


@dataclass
class Snapshot:
    as_of: float
    pub_stats: pd.DataFrame
    pub_times: dict  # publisher -> (sorted ts, wallets aligned) for clicks + conversions
    sig_counts: Counter  # (campaign, signature) -> number of wallets
    funding: pd.DataFrame  # indexed by wallet
    funder_degree: pd.Series
    hubs: set
    component_of: dict  # node -> component id (hubs excluded)
    component_size: dict
    claims: pd.DataFrame  # claims submitted up to as_of


class FeatureBuilder:
    def __init__(self, events: pd.DataFrame, funding: pd.DataFrame, claims: pd.DataFrame | None = None,
                 hub_degree: int = 80, snapshot_every: float = 3600.0):
        self.events = events.sort_values("ts", kind="stable").reset_index(drop=True)
        self.funding = funding.sort_values("ts", kind="stable").reset_index(drop=True)
        self.claims = claims if claims is not None else pd.DataFrame(columns=["wallet", "campaign", "ts"])
        self.hub_degree = hub_degree
        self.snapshot_every = snapshot_every
        self._by_wallet = {w: g for w, g in self.events.groupby("wallet", sort=False)}
        self._snap_cache: dict[float, Snapshot] = {}

    # ---------------------------------------------------------------- snapshot
    def snapshot_time(self, ts: float) -> float:
        return float(np.floor(ts / self.snapshot_every) * self.snapshot_every)

    def snapshot(self, as_of: float) -> Snapshot:
        if as_of in self._snap_cache:
            return self._snap_cache[as_of]
        ev = self.events[self.events.ts <= as_of]
        fund = self.funding[self.funding.ts <= as_of]

        # publisher statistics
        first_seen = fund.set_index("wallet").ts
        g = ev.groupby("publisher")
        counts = ev.pivot_table(index="publisher", columns="kind", values="ts", aggfunc="count", fill_value=0)
        for k in (IMPRESSION, CLICK, CONVERSION):
            if k not in counts:
                counts[k] = 0
        pub = pd.DataFrame(index=counts.index)
        pub["pub_ctr"] = counts[CLICK] / (counts[IMPRESSION] + 1)
        pub["pub_cvr"] = counts[CONVERSION] / (counts[CLICK] + 1)
        pub["pub_wallets_log"] = np.log1p(g.wallet.nunique())
        per_wallet = ev.groupby(["publisher", "wallet"]).size()
        pub["pub_top10_share"] = per_wallet.groupby(level=0).apply(
            lambda s: s.nlargest(10).sum() / s.sum()
        )
        first_on_pub = ev.groupby(["publisher", "wallet"]).ts.min().reset_index()
        first_on_pub["funded"] = first_on_pub.wallet.map(first_seen)
        first_on_pub["new"] = (first_on_pub.ts - first_on_pub.funded) < 24 * 3600
        pub["pub_new_wallet_share"] = first_on_pub.groupby("publisher").new.mean()

        # peers' timing on each publisher (clicks and conversions)
        act = ev[ev.kind != IMPRESSION]
        pub_times = {p: (grp.ts.to_numpy(), grp.wallet.to_numpy()) for p, grp in act.groupby("publisher", sort=False)}

        # action scripts per (wallet, campaign)
        sig_counts: Counter = Counter()
        for (w, c), grp in ev.groupby(["wallet", "campaign"], sort=False):
            sig_counts[(c, _signature(grp.kind.to_numpy(), grp.ts.to_numpy()))] += 1

        # funding graph
        deg = fund.groupby("funder").size()
        hubs = set(deg[deg >= self.hub_degree].index)
        G = nx.Graph()
        for f, w in zip(fund.funder.to_numpy(), fund.wallet.to_numpy()):
            if f in hubs or w in hubs:
                G.add_node(w)
            else:
                G.add_edge(f, w)
        component_of, component_size = {}, {}
        for i, comp in enumerate(nx.connected_components(G)):
            component_size[i] = len(comp)
            for n in comp:
                component_of[n] = i

        claims = self.claims[self.claims.ts <= as_of]
        snap = Snapshot(as_of, pub, pub_times, sig_counts, fund.set_index("wallet"), deg, hubs,
                        component_of, component_size, claims)
        self._snap_cache[as_of] = snap
        return snap

    # ------------------------------------------------------------- per claim
    def _wallet_events(self, wallet: str, ts: float) -> pd.DataFrame:
        g = self._by_wallet.get(wallet)
        if g is None:
            return self.events.iloc[0:0]
        return g[g.ts <= ts]

    def claim_features(self, wallet: str, campaign: int, publisher: str, ts: float,
                       snap: Snapshot | None = None) -> dict:
        snap = snap or self.snapshot(self.snapshot_time(ts))
        own = self._wallet_events(wallet, ts)
        f: dict[str, float] = {}

        # ---- behaviour
        kinds = own.kind.to_numpy()
        t = own.ts.to_numpy()
        n_i, n_c, n_v = (kinds == IMPRESSION).sum(), (kinds == CLICK).sum(), (kinds == CONVERSION).sum()
        f["n_impr_log"], f["n_click_log"], f["n_conv_log"] = np.log1p([n_i, n_c, n_v])
        f["ctr"] = n_c / (n_i + 1)
        f["cvr"] = n_v / (n_c + 1)
        f["n_publishers"] = own.publisher.nunique()
        f["n_campaigns"] = own.campaign.nunique()
        span = (t[-1] - t[0]) / 3600 if len(t) > 1 else 0.0
        f["active_span_h"] = span
        if len(t) > 2:
            iet = np.diff(t)
            iet = iet[iet > 0]
            f["iet_cv"] = float(iet.std() / iet.mean()) if len(iet) > 1 else np.nan
            f["iet_med_log"] = float(np.log1p(np.median(iet))) if len(iet) else np.nan
        else:
            f["iet_cv"] = f["iet_med_log"] = np.nan
        delays = []
        for (_, _), grp in own.groupby(["campaign", "publisher"], sort=False):
            ck = grp.ts[grp.kind == CLICK].to_numpy()
            cv = grp.ts[grp.kind == CONVERSION].to_numpy()
            if len(ck) and len(cv):
                idx = np.searchsorted(ck, cv, side="right") - 1
                ok = idx >= 0
                delays.extend((cv[ok] - ck[idx[ok]]).tolist())
        f["c2v_min_log"] = float(np.log1p(min(delays))) if delays else np.nan
        f["c2v_med_log"] = float(np.log1p(np.median(delays))) if delays else np.nan
        if len(t):
            hours = np.floor((t / 3600) % 24).astype(int)
            p = np.bincount(hours, minlength=24) / len(hours)
            p = p[p > 0]
            f["hour_entropy"] = float(-(p * np.log2(p)).sum())
            j = np.searchsorted(t, t + 60, side="right")
            f["burst_60s_share"] = float((j - np.arange(len(t))).max() / len(t))
            f["events_per_active_h"] = len(t) / max(span, 1 / 60)
        else:
            f["hour_entropy"] = f["burst_60s_share"] = f["events_per_active_h"] = np.nan
        conv_c = own.ts[(own.kind == CONVERSION) & (own.campaign == campaign)]
        f["conv_to_claim_log"] = float(np.log1p(ts - conv_c.max())) if len(conv_c) else np.nan

        # ---- funding
        if wallet in snap.funding.index:
            row = snap.funding.loc[wallet]
            funder, fts, amt = row.funder, float(row.ts), float(row.amount)
            f["wallet_age_h"] = (ts - fts) / 3600
            f["fund_to_first_event_h"] = (t[0] - fts) / 3600 if len(t) else np.nan
            deg = int(snap.funder_degree.get(funder, 0))
            f["funder_degree_log"] = np.log1p(deg)
            f["funder_is_hub"] = float(funder in snap.hubs)
            sib = snap.funding[(snap.funding.funder == funder) & ((snap.funding.ts - fts).abs() <= SIBLING_WINDOW_S)]
            f["sibling_burst_log"] = np.log1p(len(sib) - 1)
            f["sibling_amount_cv"] = float(sib.amount.std() / sib.amount.mean()) if len(sib) > 2 else np.nan
            depth, node = 1, funder
            while node in snap.funding.index and node not in snap.hubs and depth < 10:
                node = snap.funding.loc[node].funder
                depth += 1
            f["funding_depth"] = depth
            f["fund_amount_log"] = np.log10(max(amt, 1e-9))
        else:
            for k in FUNDING_FEATURES:
                f[k] = np.nan

        # ---- graph context
        comp = snap.component_of.get(wallet)
        size = snap.component_size.get(comp, 1) if comp is not None else 1
        f["comp_size_log"] = np.log1p(size)
        if comp is not None and size > 1:
            cl = snap.claims[snap.claims.campaign == campaign]
            n_comp_claims = sum(1 for w in cl.wallet if snap.component_of.get(w) == comp and w != wallet)
        else:
            n_comp_claims = 0
        f["comp_claims_campaign_log"] = np.log1p(n_comp_claims)

        acts = own[own.kind != IMPRESSION]
        hits = []
        for pub_id, grp in acts.groupby("publisher", sort=False):
            arr = snap.pub_times.get(pub_id)
            if arr is None:
                hits.extend([0] * len(grp))
                continue
            pts, pw = arr
            for x in grp.ts.to_numpy():
                lo, hi = np.searchsorted(pts, x - SYNC_WINDOW_S), np.searchsorted(pts, x + SYNC_WINDOW_S, side="right")
                hits.append(int((pw[lo:hi] != wallet).sum()))
        hits = np.asarray(hits)
        f["sync_frac"] = float((hits > 0).mean()) if len(hits) else np.nan
        f["sync_mean_log"] = float(np.log1p(hits.mean())) if len(hits) else np.nan

        own_c = own[own.campaign == campaign]
        if len(own_c):
            sig = (campaign, _signature(own_c.kind.to_numpy(), own_c.ts.to_numpy()))
            f["signature_dup_log"] = np.log1p(max(snap.sig_counts.get(sig, 0) - 1, 0))
        else:
            f["signature_dup_log"] = np.nan

        if publisher in snap.pub_stats.index:
            for k, v in snap.pub_stats.loc[publisher].items():
                f[k] = float(v)
        else:
            for k in ("pub_ctr", "pub_cvr", "pub_new_wallet_share", "pub_top10_share", "pub_wallets_log"):
                f[k] = np.nan
        return f

    def build(self, claims: pd.DataFrame) -> pd.DataFrame:
        """Features for many claims, grouped by snapshot so each snapshot is built once."""
        rows = []
        claims = claims.assign(_snap=claims.ts.map(self.snapshot_time))
        for snap_t, grp in claims.groupby("_snap", sort=True):
            snap = self.snapshot(snap_t)
            for r in grp.itertuples(index=False):
                feats = self.claim_features(r.wallet, r.campaign, r.publisher, r.ts, snap)
                feats["claim_id"] = r.claim_id
                rows.append(feats)
            self._snap_cache.pop(snap_t, None)
        out = pd.DataFrame(rows).set_index("claim_id")
        return out.reindex(claims.claim_id)[ALL_FEATURES]
