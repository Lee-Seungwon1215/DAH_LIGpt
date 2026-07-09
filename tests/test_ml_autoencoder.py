"""Tests for the real neural-network autoencoder + the SynCAN-trained artifact.

Skips cleanly where numpy or the (gitignored) dataset is unavailable, so the core
suite still runs everywhere.
"""
from __future__ import annotations

from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

from ml.autoencoder import Autoencoder  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "ml" / "models" / "syncan_ae.json"
DATA = ROOT / "ml" / "data"


def test_autoencoder_is_a_real_trained_nn():
    """Loss must decrease via backprop, and normal/anomaly must separate."""
    rng = np.random.default_rng(0)
    Xn = rng.normal(0, 1, (300, 6))
    Xa = rng.normal(0, 1, (80, 6)) + np.array([4, 0, 3, 0, 0, 2])
    ae = Autoencoder([6, 8, 3, 8, 6], seed=0).train(Xn, epochs=120, batch_size=32)
    assert ae.train_loss_[-1] < ae.train_loss_[0]                 # learning happened
    assert ae.summary()["n_parameters"] > 0
    assert ae.recon_error(Xa).mean() > ae.recon_error(Xn).mean()  # anomalies reconstruct worse
    tpr = (ae.recon_error(Xa) > ae.threshold).mean()
    fpr = (ae.recon_error(Xn) > ae.threshold).mean()
    assert tpr > 0.8 and fpr < 0.1


def test_saved_syncan_model_loads_and_scores():
    if not MODEL.exists():
        pytest.skip("SynCAN model artifact not present (run: python -m ml.train_syncan)")
    ae = Autoencoder.load(MODEL)
    assert ae.threshold is not None and ae.feat_mean is not None
    dim = ae.dims[0]
    err, is_anom = ae.score(np.zeros(dim))
    assert isinstance(err, float) and isinstance(is_anom, bool)


@pytest.mark.skipif(not (DATA / "test_plateau.csv").exists(),
                    reason="SynCAN CSVs not downloaded (gitignored)")
def test_syncan_model_detects_real_attacks():
    from ml.can_features import load_syncan, roc_auc
    ae = Autoencoder.load(MODEL)
    Xa, ya = load_syncan(str(DATA / "test_plateau.csv"), emit_every=20, max_snapshots=20_000)
    err = ae.recon_error(Xa)
    assert roc_auc(err, ya) > 0.7          # genuine detection capability on real data


CANTT_MODEL = ROOT / "ml" / "models" / "cantt_ae.json"


def test_cantt_model_loads():
    if not CANTT_MODEL.exists():
        pytest.skip("can-train-and-test model not present (run: python -m ml.train_can_frame)")
    ae = Autoencoder.load(CANTT_MODEL)
    assert ae.dims[0] == 6 and ae.threshold is not None


@pytest.mark.skipif(not (DATA / "cantt_dos2.csv").exists(),
                    reason="can-train-and-test CSVs not downloaded (gitignored)")
def test_cantt_model_generalises_second_dataset():
    """Same NN architecture, a SECOND public dataset (frame-level) -> still detects DoS."""
    from ml.can_frame_features import load_can_frames
    from ml.can_features import roc_auc
    ae = Autoencoder.load(CANTT_MODEL)
    X, y = load_can_frames(str(DATA / "cantt_dos2.csv"), window=100, max_windows=1500)
    assert roc_auc(ae.recon_error(X), y) > 0.9
