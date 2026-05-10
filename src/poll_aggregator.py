"""여론조사 가중 집계.

- 최신성 가중: 선거일 기준 D-day 가 작을수록 가중치 ↑ (지수 감쇠)
- 표본수 가중: sqrt(n) 비례
- 조사기관 가중: 1.0 동일 (필요시 history score로 차등화)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

PARTY_COLS = ["conservative", "democratic", "centrist", "undecided"]
DEFAULT_HALF_LIFE_DAYS = 14.0


def aggregate(
    polls: pd.DataFrame,
    election_date: str,
    half_life_days: float = DEFAULT_HALF_LIFE_DAYS,
) -> dict:
    """가중 평균 지지율 + 진영 환산."""
    e_date = pd.Timestamp(election_date)
    df = polls.copy()
    df["days_to_election"] = (e_date - df["poll_date"]).dt.days

    recency_w = np.power(0.5, df["days_to_election"] / half_life_days)
    sample_w = np.sqrt(df["sample_size"])
    df["weight"] = recency_w * sample_w

    weighted = {}
    total_w = df["weight"].sum()
    for col in PARTY_COLS:
        weighted[col] = float((df[col] * df["weight"]).sum() / total_w)

    decided_total = sum(weighted[c] for c in PARTY_COLS if c != "undecided")
    redistributed = {}
    for c in PARTY_COLS:
        if c == "undecided":
            continue
        redistributed[c] = round(weighted[c] / decided_total * 100, 2)

    return {
        "raw": {k: round(v, 2) for k, v in weighted.items()},
        "decided_only": redistributed,
        "n_polls": len(df),
        "latest_poll_date": df["poll_date"].max().strftime("%Y-%m-%d"),
        "weight_sum": round(float(total_w), 2),
    }


def trend(polls: pd.DataFrame, window: int = 3) -> pd.DataFrame:
    """최근 window개 조사 간 추세 (마지막 평균 - 첫 평균)."""
    if len(polls) < window * 2:
        window = max(1, len(polls) // 2)
    early = polls.head(window)[["conservative", "democratic", "centrist"]].mean()
    late = polls.tail(window)[["conservative", "democratic", "centrist"]].mean()
    return (late - early).round(2)
