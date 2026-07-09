"""Train the SAME real autoencoder on a SECOND public dataset (can-train-and-test).

Frame-level CAN features (different space than SynCAN) -> demonstrates the neural
detector generalises across public benchmarks. Trains on normal windows, evaluates
detection of DoS attacks. Run:  ./.venv/bin/python -m ml.train_can_frame
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ml.autoencoder import Autoencoder
from ml.can_features import roc_auc
from ml.can_frame_features import load_can_frames

DATA = Path(__file__).resolve().parent / "data"
MODELS = Path(__file__).resolve().parent / "models"
SEED = 5


def main() -> int:
    train_csv = DATA / "cantt_dos1.csv"
    eval_csv = DATA / "cantt_dos2.csv"
    if not train_csv.exists():
        print("can-train-and-test CSVs not present; skip.")
        return 0

    print("[1/3] windowing frames ...")
    Xtr_all, ytr_all = load_can_frames(str(train_csv), window=100)
    Xte, yte = load_can_frames(str(eval_csv), window=100)
    Xtr = Xtr_all[ytr_all == 0]                      # unsupervised: train on NORMAL windows only
    print(f"      train(normal)={len(Xtr)}  eval={len(Xte)} (attack windows={int(yte.sum())})  dim={Xtr.shape[1]}")

    print("[2/3] training autoencoder (real backprop) ...")
    ae = Autoencoder([Xtr.shape[1], 5, 3, 5, Xtr.shape[1]], seed=SEED, lr=2e-3)
    ae.train(Xtr, epochs=120, batch_size=32, threshold_pct=99.0)
    err_tr = ae.recon_error(Xtr)
    ae.threshold = max(float(np.percentile(err_tr, 99.0)), 1e-6)
    err = ae.recon_error(Xte)
    pred = err > ae.threshold
    tp = int((pred & (yte == 1)).sum()); fp = int((pred & (yte == 0)).sum())
    tn = int((~pred & (yte == 0)).sum()); fn = int((~pred & (yte == 1)).sum())
    metrics = {
        "auc": round(roc_auc(err, yte), 4),
        "tpr_recall": round(tp / (tp + fn) if (tp + fn) else 0.0, 4),
        "fpr": round(fp / (fp + tn) if (fp + tn) else 0.0, 4),
        "precision": round(tp / (tp + fp) if (tp + fp) else 0.0, 4),
        "n_eval": int(len(yte)), "n_attack": int(yte.sum()),
    }
    print(f"      loss {ae.train_loss_[0]:.3f} -> {ae.train_loss_[-1]:.3f}  | eval {metrics}")

    print("[3/3] saving model + card ...")
    MODELS.mkdir(parents=True, exist_ok=True)
    ae.save(MODELS / "cantt_ae.json")
    (MODELS / "cantt_ae_card.json").write_text(json.dumps({
        "dataset": "can-train-and-test (Lampe & Meng, Computers & Security 2024)",
        "feature_space": "frame-level windows (rate/unique-id/entropy/IAT/data-byte)",
        "task": "unsupervised CAN DoS detection", "model": ae.summary(), "eval": metrics,
    }, indent=2), encoding="utf-8")
    print("      wrote ml/models/cantt_ae.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
