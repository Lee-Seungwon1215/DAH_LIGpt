"""Train the unified live NN once on the sim's normal telemetry, then SAVE it.

The live pipeline loads this artifact and only runs inference. Evaluates false-positive
rate on clean runs and detection across every attack surface. Run:
    ./.venv/bin/python -m ml.train_sim
"""
from __future__ import annotations

import json
from pathlib import Path

from ml.sim_detector import SimNeuralDetector
from simulator.mission_simulator import MissionSimulator
from agents.red_agent import RedAgent

ROOT = Path(__file__).resolve().parent.parent
MODELS = Path(__file__).resolve().parent / "models"
SCEN = ROOT / "scenarios"


def _run_ticks(scn: str):
    sim = MissionSimulator.from_file(SCEN / scn)
    red = RedAgent.from_scenario(sim.scenario)
    out = []
    for i in range(sim.num_ticks()):
        t = round(i * sim.tick_s, 6)
        tick = sim.baseline_tick(t)
        red.apply(tick, t)
        out.append(tick)
    return out


def _clean_normal(scn: str, n: int):
    """n attack-free ticks. baseline_tick(t) is seeded per (seed,t), so sampling t on a
    fine grid yields many distinct normal realisations -> a robust 'normal' manifold."""
    sim = MissionSimulator.from_file(SCEN / scn)
    step = sim.duration_s / n
    return [sim.baseline_tick(round(i * step, 6)) for i in range(n)]


def main() -> int:
    print("[1/3] training unified NN on normal telemetry (once) ...")
    det = SimNeuralDetector().fit(_clean_normal("normal.json", 400))
    card = det.model_card()
    print(f"      dims={card['dims']} params={card['n_parameters']} "
          f"features={card['n_features']} threshold={det.ae.threshold:.4f}")

    print("[2/3] evaluating false positives (clean) + detection (attacks) ...")
    fp = {"normal.json": sum(1 for t in _clean_normal("normal.json", 61) if det.update(t).is_anomaly)}
    detect = {}
    for scn in ("combined_attack.json", "ugv_can_attack.json", "link_attack.json",
                "swarm_attack.json", "stealth_can.json", "unrecoverable_tamper.json",
                "sensor_skew.json"):
        ticks = _run_ticks(scn)
        flags = sum(1 for t in ticks if det.update(t).is_anomaly)
        detect[scn] = flags
    print(f"      false-positive flags (want ~0): {fp}")
    print(f"      attack detection flags (want >0): {detect}")

    print("[3/3] saving unified model + card ...")
    MODELS.mkdir(parents=True, exist_ok=True)
    det.save(MODELS / "sim_ae.json")
    (MODELS / "sim_ae_card.json").write_text(json.dumps({
        "role": "unified live NN over the full observable state (all attack surfaces)",
        "trained_on": "sim normal telemetry (normal.json, 60 ticks); inference-only at demo",
        "model": card, "eval": {"false_positive_flags": fp, "attack_detection_flags": detect},
    }, indent=2), encoding="utf-8")
    print("      wrote ml/models/sim_ae.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
