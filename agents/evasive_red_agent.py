"""회피형 적응 RED — 공격 '종류'는 그대로 두고, blue의 탐지 결과를 보고 '데이터를 다르게 변조'한다.

시나리오마다 그 시나리오의 공격 채널(예: CAN, GPS)을 유지하면서, 매 tick blue가 탐지했는지를 보고
변조 강도(intensity x)를 조정한다:

  * blue가 탐지  -> x를 낮춰 **더 은밀하게 변조**(임계값 밑 stealth 변형으로 넘어가 회피 시도);
  * blue가 미탐  -> x를 올려 **더 강하게 변조**(피해 극대화, 단 다시 걸리면 되돌림).

즉 채널(공격 종류)을 바꾸는 게 아니라, 같은 공격의 **데이터 모양(강도/은밀도)** 을 blue 반응에 맞춰
바꾸며 '탐지 문턱 바로 밑'을 찾아 들어가는 회피 공방이다. 모든 변조는 MOCK tick 필드 변경.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from simulator.attack_injector import AttackInjector


def apply_evasion(tick, channel: str, x: float) -> None:
    """회피 공방용 변조: x∈[0,1]에서 x≈0이면 '정상 근처'(은밀), x=1이면 '강한 공격'.

    모든 채널이 탐지 문턱을 범위 '안'에 두도록 정상값에서부터 연속적으로 키운다. 그래야 red가
    문턱 아래(회피)부터 위(탐지)까지 실제로 탐색할 수 있다 — 어떤 축은 은밀 구간이 넓고(회피 쉬움),
    어떤 축은 조금만 키워도 걸린다(회피 어려움)는 차이가 그대로 드러난다.
    """
    x = max(0.0, min(1.0, x))
    if channel == "pnt":
        if x < 0.55:
            AttackInjector.apply_pnt_bias(tick, 1.5 + x * 3.0, 1.0)       # 은밀(측방 bias, 시간오프셋 없음)
        else:
            AttackInjector.apply_pnt_drift(tick, x * 16.0)               # 노골적(시간오프셋 동반)
    elif channel == "can":
        if x < 0.55:
            AttackInjector.apply_can_stealth(tick, 100.0 + x * 95.0, 1.0)  # 은밀 rate drift
        else:
            AttackInjector.apply_can_flood(tick, 5.0, x)                 # 노골적 flood
    elif channel == "c2":
        tick.c2.latency_ms += x * 300.0                                   # 지연 +0→300 ms
    elif channel == "link":
        tick.link.rssi_dbm -= x * 22.0                                    # SNR 35 → ~-9 dB
        tick.link.noise_floor_dbm += x * 22.0
    elif channel == "sensor":
        tick.sensor.timestamp_skew_ms += x * 480.0                        # 시간오차 +0→480 ms


# 5개 공격 채널 각각을 대표 시나리오 하나로 (채널별로 회피 여지가 다름을 보여줌)
SCENARIO_CHANNEL = {
    "pnt_degradation": "pnt",       # GPS   — 정상 변동폭 큼 → 은밀 구간 있음(회피 가능)
    "ugv_can_attack": "can",        # CAN   — 은밀 rate drift 구간 있음(회피 가능)
    "c2_latency_loss": "c2",        # C2    — 작은 지연도 탐지(회피 어려움)
    "link_attack": "link",          # RF    — 작은 SNR 저하도 탐지(회피 어려움)
    "sensor_skew": "sensor",        # 센서  — 작은 스큐도 탐지(회피 어려움)
}


@dataclass
class EvadeMove:
    t: float
    x: float
    detected: bool
    reason: str


@dataclass
class EvasiveRedAgent:
    channel: str
    x: float = 0.85               # 처음엔 세게(overt) 변조 -> 걸리면 낮춰가며 회피
    step_down: float = 0.15       # 탐지되면 이만큼 은밀화
    step_up: float = 0.08         # 미탐이면 이만큼 강화
    moves: list = field(default_factory=list)

    def decide(self, blue_detected_last: bool, t: float) -> str:
        """직전 tick에서 blue가 탐지했으면 변조를 약화(은밀화), 아니면 강화."""
        if blue_detected_last:
            self.x = round(max(0.10, self.x - self.step_down), 2)
            reason = f"blue 탐지됨 → 변조를 다르게(은밀화) x={self.x}"
        else:
            self.x = round(min(1.0, self.x + self.step_up), 2)
            reason = f"미탐(회피 중) → 변조 강화 x={self.x}"
        self.moves.append(EvadeMove(t=t, x=self.x, detected=blue_detected_last, reason=reason))
        return reason

    def apply(self, tick) -> None:
        apply_evasion(tick, self.channel, self.x)
