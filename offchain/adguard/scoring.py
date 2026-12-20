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
    """Raisons en clair, la plus forte en premier, pour le tableau de bord et le journal d'audit."""
    r: list[tuple[float, str]] = []

    def num(k):
        v = f.get(k)
        return None if v is None or (isinstance(v, float) and np.isnan(v)) else v

    if (v := num("signature_dup_log")) and v > 1.0:
        r.append((v, f"même script d'action que {int(np.expm1(v))} autres portefeuilles"))
    if (v := num("comp_size_log")) and v > np.log1p(5):
        r.append((v, f"fait partie d'un cluster de financement de {int(np.expm1(v))} adresses"))
    sib, cv = num("sibling_burst_log"), num("sibling_amount_cv")
    if sib and sib > np.log1p(3) and cv is not None and cv < 0.08:
        r.append((sib + 1, f"financé avec {int(np.expm1(sib))} autres portefeuilles en moins de 3 h, montants quasi identiques"))
    if (v := num("c2v_min_log")) is not None and v < np.log1p(5):
        r.append((3.0, f"conversion {np.expm1(v):.1f} s après le clic".replace(".", ",", 1)))
    if (v := num("iet_cv")) is not None and v < 0.35 and (num("n_impr_log") or 0) > 3:
        r.append((2.5, "intervalles entre événements d'une régularité de machine"))
    if (v := num("ctr")) is not None and v > 0.25 and (num("n_impr_log") or 0) > 2:
        r.append((2.0, f"taux de clic de {v * 100:.0f} %"))
    if (v := num("pub_top10_share")) is not None and v > 0.6:
        r.append((2.0, f"l'éditeur reçoit {v * 100:.0f} % de son trafic de 10 portefeuilles"))
    if (v := num("wallet_age_h")) is not None and v < 24:
        r.append((1.0, f"portefeuille financé {v:.0f} h avant la demande"))
    if (v := num("sync_frac")) is not None and v > 0.3:
        r.append((1.5, f"{v * 100:.0f} % des actions à moins de 2 s d'un autre portefeuille sur le même éditeur"))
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
