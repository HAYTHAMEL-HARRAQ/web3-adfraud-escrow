"""Dashboard: campaigns, claims, risk scores, escrow decisions and the interaction graph.

    python -m adguard.dashboard [--network localhost] [--port 8000]
"""

from __future__ import annotations

import argparse
import json
import os
import threading
from collections import Counter
from pathlib import Path

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from web3 import Web3

from .chain import ROOT, STATUS, Deployment, Indexer, connect
from .oracle import STATE

STATIC = Path(__file__).parent / "static"
TRUTH = ROOT / "state" / "demo_truth.json"
MODEL_META = Path(__file__).resolve().parents[1] / "models" / "risk_model.json"


def create_app(network: str = "localhost", rpc: str | None = None) -> FastAPI:
    app = FastAPI(title="Tableau de bord du séquestre anti-fraude")
    w3 = connect(rpc)
    dep = Deployment.load(network)
    registry, escrow = dep.contracts(w3)
    indexer = Indexer(w3, dep)
    lock = threading.Lock()

    def sync():
        with lock:
            indexer.sync()

    def read_json(p: Path) -> dict:
        return json.loads(p.read_text()) if p.exists() else {}

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/api/state")
    def state():
        sync()
        st, truth, meta = read_json(STATE), read_json(TRUTH), read_json(MODEL_META)
        n = escrow.functions.campaignCount().call()
        campaigns = []
        for cid in range(1, n + 1):
            c = escrow.functions.campaigns(cid).call()
            ev = {k: registry.functions.eventCount(cid, i).call() for i, k in enumerate(["impressions", "clicks", "conversions"])}
            campaigns.append({"id": cid, "advertiser": c[0], "reward_eth": float(Web3.from_wei(c[1], "ether")),
                              "available_eth": float(Web3.from_wei(c[2], "ether")),
                              "reserved_eth": float(Web3.from_wei(c[3], "ether")),
                              "approve_below": c[4], "block_at_or_above": c[5],
                              "challenge_window_h": c[6] / 3600, "active": c[7], **ev})
        claims = []
        for e in st.get("claims", {}).values():
            row = {k: e.get(k) for k in ("claim_id", "wallet", "campaign", "publisher", "submitted_at", "risk_bps",
                                         "decision", "reasons", "status", "settle_tx", "disputed", "finalized")}
            if truth:
                t = truth["wallets"].get(e["wallet"], {})
                row["truth"] = t.get("fraud_type")
            claims.append(row)
        claims.sort(key=lambda r: -(r["risk_bps"] or 0))
        counts = Counter(("disputed" if c.get("disputed") else c["status"]) for c in claims)
        paid_wei = sum(1 for c in claims if c["status"] == "approved")
        demo_eval = None
        if truth:
            by = {}
            for c in claims:
                t = c.get("truth") or "unknown"
                s = "disputed" if c.get("disputed") else c["status"]
                by.setdefault(t, Counter())[s] += 1
            demo_eval = {k: dict(v) for k, v in by.items()}
        return {
            "network": network, "chain_id": dep.chain_id, "registry": dep.registry, "escrow": dep.escrow,
            "block": indexer.next_block - 1, "events_indexed": len(indexer.events),
            "model": {"version": meta.get("model_version"), "approve_below_bps": meta.get("approve_below_bps"),
                      "block_at_or_above_bps": meta.get("block_at_or_above_bps"),
                      "test": meta.get("results", {}).get("gbm_graph", {}).get("test"),
                      "hard": meta.get("results", {}).get("gbm_graph", {}).get("hard")},
            "campaigns": campaigns, "claims": claims, "counts": dict(counts), "paid_claims": paid_wei,
            "demo_eval": demo_eval,
        }

    @app.get("/api/graph")
    def graph(claim_id: int | None = None, limit: int = 600):
        """Funding + interaction graph. With claim_id: the claimant's neighbourhood."""
        sync()
        st, truth = read_json(STATE), read_json(TRUTH)
        claims = st.get("claims", {})
        fund = indexer.funding.set_index("wallet")
        deg = indexer.funding.groupby("funder").size()
        hubs = set(deg[deg >= 80].index)
        claim_by_wallet = {}
        for e in claims.values():
            prev = claim_by_wallet.get(e["wallet"])
            if prev is None or (e.get("risk_bps") or 0) > (prev.get("risk_bps") or 0):
                claim_by_wallet[e["wallet"]] = e
        nodes, edges = {}, []

        def label(a: str) -> str:
            return a[:6] + "…" + a[-4:]

        def add_wallet(w):
            e = claim_by_wallet.get(w)
            status = ("disputed" if e and e.get("disputed") else e.get("status")) if e else "no_claim"
            nodes[w] = {"id": w, "label": label(w), "type": "wallet", "status": status,
                        "risk": e.get("risk_bps") if e else None,
                        "truth": truth.get("wallets", {}).get(w, {}).get("fraud_type") if truth else None}

        def add_funder(f):
            if f not in nodes:
                nodes[f] = {"id": f, "label": "exchange" if f in hubs else label(f),
                            "type": "hub" if f in hubs else "funder"}

        if claim_id is not None:
            e = claims.get(str(claim_id))
            if not e:
                raise HTTPException(404, "unknown claim")
            seeds = {e["wallet"]}
            if e["wallet"] in fund.index:
                f = fund.loc[e["wallet"]].funder
                if f not in hubs:
                    sib = fund[fund.funder == f].index.tolist()[:60]
                    seeds |= set(sib)
                    up = f
                    for _ in range(3):  # walk up a peeling chain
                        if up in fund.index and fund.loc[up].funder not in hubs:
                            up = fund.loc[up].funder
                            seeds |= set(fund[fund.funder == up].index.tolist()[:20])
        else:
            seeds = set(sorted(claim_by_wallet, key=lambda w: -(claim_by_wallet[w].get("risk_bps") or 0))[:limit])

        for w in seeds:
            if w in fund.index and w not in deg.index:
                add_wallet(w)
            elif w in claim_by_wallet:
                add_wallet(w)
        for w in list(nodes):
            if w in fund.index:
                f = fund.loc[w].funder
                add_funder(f)
                edges.append({"source": f, "target": w, "kind": "funding"})
                g = f
                while g in fund.index and g not in hubs and len(nodes) < 3 * limit:
                    p = fund.loc[g].funder
                    add_funder(p)
                    edges.append({"source": p, "target": g, "kind": "funding"})
                    g = p
        ev = indexer.events
        ev = ev[ev.wallet.isin([n for n, d in nodes.items() if d["type"] == "wallet"])]
        inter = ev.groupby(["wallet", "publisher"]).size().reset_index(name="n")
        for r in inter.itertuples(index=False):
            if r.publisher not in nodes:
                col = truth.get("publishers", {}).get(r.publisher, {}).get("colluding") if truth else None
                nodes[r.publisher] = {"id": r.publisher, "label": "éditeur " + label(r.publisher), "type": "publisher",
                                      "colluding": col}
            edges.append({"source": r.wallet, "target": r.publisher, "kind": "interaction", "n": int(r.n)})
        return {"nodes": list(nodes.values()), "edges": edges}

    return app


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--network", default="localhost")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    load_dotenv(ROOT / ".env")
    rpc = os.environ.get("SEPOLIA_RPC_URL") if a.network == "sepolia" else None
    uvicorn.run(create_app(a.network, rpc), host=a.host, port=a.port)


if __name__ == "__main__":
    main()
