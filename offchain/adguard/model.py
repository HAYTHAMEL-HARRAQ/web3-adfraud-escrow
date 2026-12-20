"""Train and evaluate the fraud risk model on independent synthetic worlds.

Evaluation is done on worlds the model never saw (different seeds, sizes and fraud
parameters), plus a "hard" set where fraudsters make a real effort to look human.
Nothing about wallet ids, ring ids or publisher ids is a feature, so the model cannot
memorise them.

Run:  python -m adguard.model --out models/ --report ../docs/model_report.md
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import ALL_FEATURES, BEHAVIOUR_FEATURES, FeatureBuilder
from .simulate import WorldConfig, simulate

SCALE = 10_000  # basis points, as in FraudAwareEscrow

TRAIN = [WorldConfig(seed=100 + i, n_honest=n, stealth=s)
         for i, (n, s) in enumerate([(1500, 0.0), (2500, 0.2), (3500, 0.0), (2000, 0.4),
                                     (3000, 0.1), (1800, 0.3), (4000, 0.0), (2200, 0.5)])]
VALID = [WorldConfig(seed=200 + i, n_honest=n, stealth=s)
         for i, (n, s) in enumerate([(2500, 0.2), (1600, 0.0), (3000, 0.4)])]
TEST = [WorldConfig(seed=300 + i, n_honest=n, stealth=s)
        for i, (n, s) in enumerate([(3000, 0.0), (2000, 0.2), (3500, 0.3)])]
HARD = [WorldConfig(seed=400 + i, n_honest=n, stealth=0.8,
                    rings={"click_farm": 2, "bot": 1, "sybil_airdrop": 1, "stealth_sybil": 3})
        for i, n in enumerate([2500, 3000])]


def world_features(cfg: WorldConfig) -> pd.DataFrame:
    w = simulate(cfg)
    X = FeatureBuilder(w.events, w.funding, w.claims).build(w.claims)
    meta = w.claims.set_index("claim_id")[["label", "label_noisy", "fraud_type"]]
    out = X.join(meta)
    out["world"] = cfg.seed
    return out.reset_index()


def load_split(cfgs: list[WorldConfig], cache: Path, workers: int) -> pd.DataFrame:
    cache.mkdir(parents=True, exist_ok=True)
    todo = [c for c in cfgs if not (cache / f"world_{c.seed}.csv.gz").exists()]
    if todo:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for cfg, df in zip(todo, ex.map(world_features, todo)):
                df.to_csv(cache / f"world_{cfg.seed}.csv.gz", index=False)
    return pd.concat([pd.read_csv(cache / f"world_{c.seed}.csv.gz") for c in cfgs], ignore_index=True)


# ----------------------------------------------------------------- models
class RulesBaseline:
    """What a hand-written filter would do: thresholds on CTR, speed and volume."""

    name = "Rules (CTR / speed / volume)"

    def fit(self, X, y):
        return self

    def predict_proba(self, X):
        s = ((X["ctr"] > 0.25).astype(float) + (np.expm1(X["c2v_min_log"]) < 5).astype(float)
             + (X["events_per_active_h"] > 30).astype(float)) / 3
        return np.c_[1 - s, s]


def make_models() -> dict:
    return {
        "rules": (RulesBaseline(), BEHAVIOUR_FEATURES),
        "logreg_behaviour": (make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                                           LogisticRegression(max_iter=2000)), BEHAVIOUR_FEATURES),
        "gbm_behaviour": (HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                                         l2_regularization=1.0, random_state=0), BEHAVIOUR_FEATURES),
        "gbm_graph": (HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                                     l2_regularization=1.0, random_state=0), ALL_FEATURES),
    }


MODEL_NAMES = {
    "rules": "Baseline à règles (CTR, vitesse, volume)",
    "logreg_behaviour": "Régression logistique, comportement seul",
    "gbm_behaviour": "Gradient boosting, comportement seul",
    "gbm_graph": "Gradient boosting, comportement + financement + graphe",
}

TYPE_NAMES = {
    "honest": "honnête",
    "click_farm": "ferme de clics",
    "bot": "bot",
    "sybil_airdrop": "ferme d'airdrop Sybil",
    "stealth_sybil": "Sybil furtif",
}


def pct(x: float) -> str:
    """French percentage: 12,3 %."""
    return f"{x * 100:.1f}".replace(".", ",") + " %"


def dec(x: float, n: int = 3) -> str:
    return f"{x:.{n}f}".replace(".", ",")


# ------------------------------------------------------------ evaluation
def recall_at_fpr(y, p, fpr_target=0.01) -> float:
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.interp(fpr_target, fpr, tpr))


def choose_thresholds(y, p, max_fraud_leak=0.03, min_block_precision=0.99) -> tuple[float, float]:
    """approve if p < t_approve, block if p >= t_block, challenge otherwise."""
    grid = np.unique(np.r_[0.0, p, 1.0])
    fraud = p[y == 1]
    t_approve = 0.0
    for t in grid:
        if (fraud < t).mean() <= max_fraud_leak:
            t_approve = t
        else:
            break
    t_block = 1.0
    for t in grid[::-1]:
        sel = p >= t
        if sel.sum() == 0:
            continue
        if y[sel].mean() >= min_block_precision:
            t_block = t
        else:
            break
    t_block = max(t_block, t_approve)
    return float(t_approve), float(t_block)


def decisions(p, t_approve, t_block) -> np.ndarray:
    return np.where(p < t_approve, "approve", np.where(p >= t_block, "block", "challenge"))


def escrow_table(df: pd.DataFrame, p, t_approve, t_block) -> pd.DataFrame:
    d = decisions(p, t_approve, t_block)
    tab = pd.crosstab(df["fraud_type"], d, normalize="index").reindex(columns=["approve", "challenge", "block"], fill_value=0)
    tab["claims"] = df["fraud_type"].value_counts()
    order = ["honest", "click_farm", "bot", "sybil_airdrop", "stealth_sybil"]
    return tab.reindex([o for o in order if o in tab.index])


def evaluate(df, p, t_approve, t_block) -> dict:
    y = df["label"].to_numpy()
    d = decisions(p, t_approve, t_block)
    honest, fraud = y == 0, y == 1
    return {
        "claims": int(len(y)),
        "fraud_rate": round(float(y.mean()), 3),
        "roc_auc": round(float(roc_auc_score(y, p)), 4),
        "pr_auc": round(float(average_precision_score(y, p)), 4),
        "recall_at_1pct_fpr": round(recall_at_fpr(y, p), 4),
        "fraud_auto_paid": round(float((d[fraud] == "approve").mean()), 4),
        "fraud_blocked": round(float((d[fraud] == "block").mean()), 4),
        "honest_auto_paid": round(float((d[honest] == "approve").mean()), 4),
        "honest_challenged": round(float((d[honest] == "challenge").mean()), 4),
        "honest_blocked": round(float((d[honest] == "block").mean()), 4),
    }


def train(out: Path, cache: Path, report: Path | None, workers: int = 4) -> dict:
    t0 = time.time()
    tr, va, te, hard = (load_split(s, cache, workers) for s in (TRAIN, VALID, TEST, HARD))
    print(f"caractéristiques prêtes en {time.time() - t0:.0f} s : entraînement={len(tr)} validation={len(va)} test={len(te)} difficile={len(hard)}")

    results, curves = {}, {}
    fitted = {}
    for key, (model, feats) in make_models().items():
        model.fit(tr[feats], tr["label_noisy"])  # train on imperfect review labels
        raw_va = model.predict_proba(va[feats])[:, 1]
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(raw_va, va["label_noisy"])

        def predict(df, model=model, feats=feats, iso=iso):
            return iso.predict(model.predict_proba(df[feats])[:, 1])

        p_va = predict(va)
        t_a, t_b = choose_thresholds(va["label_noisy"].to_numpy(), p_va)
        results[key] = {
            "thresholds": {"approve_below": t_a, "block_at_or_above": t_b},
            "test": evaluate(te, predict(te), t_a, t_b),
            "hard": evaluate(hard, predict(hard), t_a, t_b),
        }
        curves[key] = (predict(te), predict(hard))
        fitted[key] = (model, iso, feats, predict)
        print(f"{key:18s} PR-AUC test {results[key]['test']['pr_auc']:.3f}  PR-AUC difficile {results[key]['hard']['pr_auc']:.3f}")

    model, iso, feats, predict = fitted["gbm_graph"]
    th = results["gbm_graph"]["thresholds"]
    out.mkdir(parents=True, exist_ok=True)
    blob = {"model": model, "calibrator": iso, "features": feats}
    joblib.dump(blob, out / "risk_model.joblib")
    digest = hashlib.sha256((out / "risk_model.joblib").read_bytes()).hexdigest()[:16]
    meta = {
        "model_version": f"gbm-graph-{digest}",
        "features": feats,
        "approve_below_bps": int(round(th["approve_below"] * SCALE)),
        "block_at_or_above_bps": int(round(th["block_at_or_above"] * SCALE)),
        "results": results,
        "worlds": {k: [asdict(c) for c in v] for k, v in
                   {"train": TRAIN, "valid": VALID, "test": TEST, "hard": HARD}.items()},
        "trained_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (out / "risk_model.json").write_text(json.dumps(meta, indent=2, default=str))

    if report is not None:
        write_report(report, results, te, hard, curves, predict, th, model, feats, va)
    print(f"terminé en {time.time() - t0:.0f} s -> {out}")
    return meta


# --------------------------------------------------------------- report
def write_report(path: Path, results, te, hard, curves, predict, th, model, feats, va):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.inspection import permutation_importance
    from sklearn.metrics import precision_recall_curve

    fig_dir = path.parent / "img"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, (df, idx, title) in zip(axes, [(te, 0, "Mondes de test"), (hard, 1, "Mondes difficiles (fraude furtive)")]):
        for key, (pt, ph) in curves.items():
            p = (pt, ph)[idx]
            prec, rec, _ = precision_recall_curve(df["label"], p)
            ax.plot(rec, prec, label=f"{MODEL_NAMES[key]} (AP {dec(average_precision_score(df['label'], p))})")
        ax.set_title(title)
        ax.set_xlabel("Rappel")
        ax.set_ylabel("Précision")
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(fig_dir / "pr_curves.png", dpi=130)
    plt.close(fig)

    both = pd.concat([te, hard], ignore_index=True)
    pi = permutation_importance(model, both[feats], both["label"], scoring="average_precision",
                                n_repeats=3, random_state=0)
    imp = pd.Series(pi.importances_mean, index=feats).sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(7, 6))
    imp.head(15)[::-1].plot.barh(ax=ax, color="#3b6ea5")
    ax.set_title("Importance par permutation (baisse de la PR-AUC), test + difficile")
    fig.tight_layout()
    fig.savefig(fig_dir / "feature_importance.png", dpi=130)
    plt.close(fig)

    def metrics_table(split):
        rows = ["| Modèle | ROC-AUC | PR-AUC | Rappel à 1 % de FPR | Fraude payée auto. | Honnêtes payés auto. | Honnêtes en contestation | Honnêtes bloqués |",
                "|---|---|---|---|---|---|---|---|"]
        for key, r in results.items():
            m = r[split]
            rows.append(f"| {MODEL_NAMES[key]} | {dec(m['roc_auc'])} | {dec(m['pr_auc'])} | {dec(m['recall_at_1pct_fpr'])} | "
                        f"{pct(m['fraud_auto_paid'])} | {pct(m['honest_auto_paid'])} | {pct(m['honest_challenged'])} | {pct(m['honest_blocked'])} |")
        return "\n".join(rows)

    def escrow_md(df):
        tab = escrow_table(df, predict(df), th["approve_below"], th["block_at_or_above"])
        rows = ["| Type de demande | Demandes | Approuvées | Période de contestation | Bloquées |", "|---|---|---|---|---|"]
        for t, r in tab.iterrows():
            rows.append(f"| {TYPE_NAMES.get(t, t)} | {int(r['claims'])} | {pct(r['approve'])} | {pct(r['challenge'])} | {pct(r['block'])} |")
        return "\n".join(rows)

    t, h = results["gbm_graph"]["test"], results["gbm_graph"]["hard"]
    text = f"""# Rapport du modèle de risque de fraude

Généré par `python -m adguard.model`. Tous les chiffres ci-dessous proviennent de mondes
synthétiques que le modèle n'a jamais vus pendant l'entraînement. Les seuils ont été choisis sur
des mondes de validation distincts. L'entraînement et la validation utilisent des étiquettes
comportant 1 % d'erreurs aléatoires (revue manuelle imparfaite) ; les métriques de test utilisent
les vraies étiquettes du simulateur.

## Données

| Jeu | Mondes | Demandes | Part de fraude |
|---|---|---|---|
| Entraînement | {len(TRAIN)} | (non notées) | |
| Validation (calibration + seuils) | {len(VALID)} | {len(va)} | {pct(va['label'].mean())} |
| Test | {len(TEST)} | {t['claims']} | {pct(t['fraud_rate'])} |
| Difficile (fraude furtive, anneaux plus déguisés) | {len(HARD)} | {h['claims']} | {pct(h['fraud_rate'])} |

Chaque monde a sa propre graine aléatoire, son nombre de portefeuilles honnêtes (de 1 500 à 4 000)
et son niveau de « furtivité » de la fraude (0 = fraude de manuel, 0,8 = les fraudeurs rendent
aléatoires les délais, les montants et les éditeurs).

## Seuils du séquestre (choisis en validation)

* **Approuver** si le risque < **{dec(th['approve_below'], 4)}** ({int(round(th['approve_below'] * SCALE))} pb) : au plus
  3 % de la fraude de validation serait payée automatiquement.
* **Bloquer** si le risque ≥ **{dec(th['block_at_or_above'], 4)}** ({int(round(th['block_at_or_above'] * SCALE))} pb) : au moins
  99 % des demandes de validation bloquées étaient frauduleuses.
* Entre les deux, la demande part en **période de contestation**.

## Mondes de test

{metrics_table('test')}

{escrow_md(te)}

## Mondes difficiles

{metrics_table('hard')}

{escrow_md(hard)}

![Courbes précision-rappel](img/pr_curves.png)

![Importance des caractéristiques](img/feature_importance.png)

Caractéristiques les plus importantes (importance par permutation) : {', '.join(imp.head(8).index)}.

## Lecture honnête

* Les mondes synthétiques sont construits par le même auteur que le modèle : les scores absolus
  sont donc optimistes. Ce que l'expérience montre vraiment, c'est la valeur *relative* des
  caractéristiques de graphe : comparez les lignes « comportement seul » avec la ligne graphe,
  surtout sur les mondes difficiles.
* La baseline à règles ne donne que quelques valeurs de score distinctes : avec les mêmes règles de
  choix des seuils, elle envoie toutes les demandes en contestation.
* Les anneaux Sybil furtifs financés via des exchanges sont le point le plus faible. Leur graphe de
  financement ressemble à celui d'utilisateurs ordinaires, donc le modèle s'appuie sur la jeunesse,
  la faible activité et la réutilisation de scripts.
* Les seuils arbitrent entre le temps d'attente des utilisateurs honnêtes (période de contestation)
  et la fraude qui passe. Ils sont fixés par campagne dans le séquestre : un annonceur peut donc
  choisir une politique plus stricte ou plus souple.
* Des données réelles demanderaient de gérer le bruit d'étiquetage, de surveiller la dérive et de
  réentraîner périodiquement.
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("models"))
    ap.add_argument("--cache", type=Path, default=Path("data/features"))
    ap.add_argument("--report", type=Path, default=Path("../docs/model_report.md"))
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    train(a.out, a.cache, a.report, a.workers)


if __name__ == "__main__":
    main()
