"""앙상블: 여론조사 + 인구통계 모델 + 직전선거 추세."""
from __future__ import annotations

import numpy as np
import pandas as pd

DEFAULT_WEIGHTS = {"poll": 0.60, "demographic": 0.30, "prior_trend": 0.10}


def prior_trend_estimate(panel: pd.DataFrame) -> dict:
    """직전 선거(2022) 결과를 인구가중 시 평균으로 anchor.

    2018→2022 외삽은 정권교체급 일회성 swing 을 과외삽하므로 사용하지 않는다.
    2022 양자대결 결과 그대로 사용 (centrist 거의 0).
    """
    pop = panel["population"]
    w = pop / pop.sum()
    cons_22 = float((panel["conservative_2022"] * w).sum())
    dem_22 = float((panel["democratic_2022"] * w).sum())

    raw = np.array([cons_22, dem_22, 0.5])
    raw = raw / raw.sum() * 100
    return {
        "conservative": round(float(raw[0]), 2),
        "democratic": round(float(raw[1]), 2),
        "centrist": round(float(raw[2]), 2),
    }


def blend_citywide(
    poll_decided: dict,
    demographic_city: dict,
    prior: dict,
    weights: dict | None = None,
) -> dict:
    w = weights or DEFAULT_WEIGHTS
    out = {}
    for party in ("conservative", "democratic", "centrist"):
        out[party] = round(
            w["poll"] * poll_decided.get(party, 0.0)
            + w["demographic"] * demographic_city.get(party, 0.0)
            + w["prior_trend"] * prior.get(party, 0.0),
            2,
        )
    s = sum(out.values())
    return {k: round(v / s * 100, 2) for k, v in out.items()}


def winner(blend: dict, candidates: list[dict]) -> dict:
    bloc_to_cand = {c["bloc"]: c for c in candidates}
    sorted_blocs = sorted(blend.items(), key=lambda kv: kv[1], reverse=True)
    top_bloc, top_share = sorted_blocs[0]
    runner_bloc, runner_share = sorted_blocs[1]
    margin = round(top_share - runner_share, 2)
    return {
        "winner_bloc": top_bloc,
        "winner_candidate": bloc_to_cand.get(top_bloc, {}).get("name", "?"),
        "winner_party": bloc_to_cand.get(top_bloc, {}).get("party", "?"),
        "winner_share": top_share,
        "runner_up_bloc": runner_bloc,
        "runner_up_candidate": bloc_to_cand.get(runner_bloc, {}).get("name", "?"),
        "runner_up_share": runner_share,
        "margin_pp": margin,
        "confidence": confidence_label(margin),
    }


def confidence_label(margin_pp: float) -> str:
    if margin_pp >= 8:
        return "High (안정 우세)"
    if margin_pp >= 4:
        return "Medium (우세)"
    if margin_pp >= 1.5:
        return "Low (경합 우세)"
    return "Toss-up (초박빙)"


def monte_carlo_simulation(blend: dict, n: int = 5000, sigma_pp: float = 2.5) -> dict:
    """진영 득표율에 ±sigma_pp 표준편차 노이즈 → 승률 추정."""
    rng = np.random.default_rng(42)
    blocs = list(blend.keys())
    shares = np.array([blend[b] for b in blocs])
    noise = rng.normal(0, sigma_pp, size=(n, len(blocs)))
    sims = shares + noise
    sims = np.clip(sims, 0.5, None)
    sims = sims / sims.sum(axis=1, keepdims=True) * 100
    winners = np.argmax(sims, axis=1)
    return {blocs[i]: round(float((winners == i).mean()) * 100, 2) for i in range(len(blocs))}
