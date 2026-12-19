"""Load the trained model and turn a claim into a risk score (basis points) with reasons."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .features import FeatureBuilder

MODEL_DIR = Path(__file__).resolve().parents[1] / "models"


def explain(f: dict) -> list[str]:
    """Plain-language reasons, strongest first, for the dashboard and the audit log."""
    r: list[tuple[float, str]] = []

    def num(k):
        v = f.get(k)
        return None if v is None or (isinstance(v, float) and np.isnan(v)) else v

    if (v := num("signature_dup_log")) and v > 1.0:
        r.append((v, f"same action script as {int(np.expm1(v))} other wallets"))
    if (v := num("comp_size_log")) and v > np.log1p(5):
        r.append((v, f"part of a funding cluster of {int(np.expm1(v))} addresses"))
    sib, cv = num("sibling_burst_log"), num("sibling_amount_cv")
    if sib and sib > np.log1p(3) and cv is not None and cv < 0.08:
        r.append((sib + 1, f"funded with {int(np.expm1(sib))} other wallets within 3 h, near-identical amounts"))
    if (v := num("c2v_min_log")) is not None and v < np.log1p(5):
        r.append((3.0, f"converted {np.expm1(v):.1f} s after clicking"))
    if (v := num("iet_cv")) is not None and v < 0.35 and (num("n_impr_log") or 0) > 3:
        r.append((2.5, "machine-regular timing between events"))
    if (v := num("ctr")) is not None and v > 0.25 and (num("n_impr_log") or 0) > 2:
        r.append((2.0, f"click-through rate {v:.0%}"))
    if (v := num("pub_top10_share")) is not None and v > 0.6:
        r.append((2.0, f"publisher gets {v:.0%} of its traffic from 10 wallets"))
    if (v := num("wallet_age_h")) is not None and v < 24:
        r.append((1.0, f"wallet funded {v:.0f} h before claiming"))
    if (v := num("sync_frac")) is not None and v > 0.3:
        r.append((1.5, f"{v:.0%} of actions within 2 s of another wallet on the same publisher"))
    return [t for _, t in sorted(r, key=lambda x: -x[0])[:4]]


class RiskScorer:
    def __init__(self, model_dir: Path = MODEL_DIR):
        blob = joblib.load(model_dir / "risk_model.joblib")
        self.model, self.calibrator, self.features = blob["model"], blob["calibrator"], blob["features"]
        self.meta = json.loads((model_dir / "risk_model.json").read_text())
        self.version = self.meta["model_version"]
        self.approve_below = self.meta["approve_below_bps"]
        self.block_at_or_above = self.meta["block_at_or_above_bps"]

    def probability(self, X: pd.DataFrame) -> np.ndarray:
        raw = self.model.predict_proba(X[self.features])[:, 1]
        return self.calibrator.predict(raw)

    def score_claim(self, fb: FeatureBuilder, wallet: str, campaign: int, publisher: str, ts: float) -> dict:
        f = fb.claim_features(wallet, campaign, publisher, ts)
        p = float(self.probability(pd.DataFrame([f]))[0])
        bps = int(np.clip(round(p * 10_000), 0, 10_000))
        return {"risk_bps": bps, "probability": p, "features": f, "reasons": explain(f)}

    def decision(self, bps: int, approve_below: int | None = None, block_at_or_above: int | None = None) -> str:
        a = self.approve_below if approve_below is None else approve_below
        b = self.block_at_or_above if block_at_or_above is None else block_at_or_above
        return "approve" if bps < a else "block" if bps >= b else "challenge"
