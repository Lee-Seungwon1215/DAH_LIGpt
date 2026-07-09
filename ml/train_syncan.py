"""Train the real autoencoder NN on the public SynCAN CAN-IDS dataset (unsupervised).

Trains on NORMAL traffic only, calibrates an anomaly threshold from the normal
reconstruction-error distribution, then evaluates detection on the held-out attack
test sets (labels used only for scoring). Saves the trained weights + a model card.

Run:  ./.venv/bin/python -m ml.train_syncan
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ml.autoencoder import Autoencoder
from ml.can_features import load_syncan, roc_auc

DATA = Path(__file__).resolve().parent / "data"
MODELS = Path(__file__).resolve().parent / "models"
SEED = 7


def _metrics(err: np.ndarray, y: np.ndarray, thr: float) -> dict:
    pred = err > thr
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tpr = tp / (tp + fn) if (tp + fn) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    f1 = 2 * prec * tpr / (prec + tpr) if (prec + tpr) else 0.0
    return {"tpr_recall": round(tpr, 4), "fpr": round(fpr, 4),
            "precision": round(prec, 4), "f1": round(f1, 4),
            "auc": round(roc_auc(err, y), 4), "n": int(len(y)), "n_attack": int(y.sum())}


def main() -> int:
    print("[1/4] loading normal training snapshots ...")
    Xn, _ = load_syncan(str(DATA / "test_normal.csv"), emit_every=8, max_snapshots=120_000)
    # split a normal holdout for threshold calibration + FPR measurement
    rng = np.random.default_rng(SEED)
    idx = rng.permutation(len(Xn))
    Xtr, Xcal = Xn[idx[:100_000]], Xn[idx[100_000:]]
    print(f"      train={len(Xtr)}  calib(normal holdout)={len(Xcal)}  features={Xn.shape[1]}")

    print("[2/4] training autoencoder (real backprop, numpy) ...")
    ae = Autoencoder([Xn.shape[1], 16, 8, 16, Xn.shape[1]], seed=SEED, lr=1e-3)
    ae.train(Xtr, epochs=40, batch_size=128, threshold_pct=99.5)
    print(f"      loss: {ae.train_loss_[0]:.4f} -> {ae.train_loss_[-1]:.4f}  "
          f"({len(ae.train_loss_)} epochs, {ae.summary()['n_parameters']} params)")
    print(f"      anomaly threshold (99.5pct of normal recon error) = {ae.threshold:.5f}")

    print("[3/4] evaluating on held-out attack test sets ...")
    results = {}
    # normal holdout: expect near-zero false-positive rate
    err_cal = ae.recon_error(Xcal)
    results["normal_holdout_fpr"] = round(float((err_cal > ae.threshold).mean()), 4)
    for name in ("test_plateau.csv", "test_flooding.csv"):
        p = DATA / name
        if not p.exists():
            continue
        Xa, ya = load_syncan(str(p), emit_every=8, max_snapshots=80_000)
        err = ae.recon_error(Xa)
        results[name] = _metrics(err, ya, ae.threshold)
        print(f"      {name:20s} {results[name]}")
    print(f"      normal_holdout_fpr = {results['normal_holdout_fpr']}")

    print("[4/4] saving model + card ...")
    MODELS.mkdir(parents=True, exist_ok=True)
    ae.save(MODELS / "syncan_ae.json")
    card = {
        "dataset": "SynCAN (Hanselmann et al., CANet, IEEE Access 2020)",
        "task": "unsupervised CAN intrusion detection (train normal, detect anomalies)",
        "model": ae.summary(),
        "eval": results,
    }
    (MODELS / "syncan_ae_card.json").write_text(json.dumps(card, indent=2), encoding="utf-8")
    print("      wrote ml/models/syncan_ae.json + syncan_ae_card.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
