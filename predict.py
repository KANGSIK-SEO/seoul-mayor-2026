"""서울시장 2026 선거 예측 - 메인 엔트리.

실행: python predict.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src import data_loader, demographic_model, ensemble, poll_aggregator, visualize


def section(title: str):
    bar = "=" * 70
    print(f"\n{bar}\n  {title}\n{bar}")


def main():
    cands_meta = data_loader.load_candidates()
    election_date = cands_meta["election"]["date"]
    candidates = cands_meta["candidates"]

    section("0. 선거 정보")
    print(f"  선거명: {cands_meta['election']['name']}")
    print(f"  선거일: {election_date}")
    for c in candidates:
        tag = "[현직]" if c.get("incumbent") else ""
        print(f"   - [{c['bloc']:<12}] {c['name']} ({c['party']}) {tag}")

    section("1. 데이터 로딩")
    panel = data_loader.build_district_panel()
    polls = data_loader.load_polls()
    print(f"  자치구 패널: {panel.shape[0]}개 자치구 × {panel.shape[1]}개 변수")
    print(f"  여론조사: {len(polls)}건 ({polls['poll_date'].min().date()} ~ {polls['poll_date'].max().date()})")

    section("2. 여론조사 가중 집계")
    poll_agg = poll_aggregator.aggregate(polls, election_date)
    print(f"  최근 N={poll_agg['n_polls']}건, 마지막 조사: {poll_agg['latest_poll_date']}")
    print(f"  원본 가중평균: {poll_agg['raw']}")
    print(f"  부동층 재배분 후: {poll_agg['decided_only']}")
    print(f"  최근 추세 (말기 vs 초기, %p): {poll_aggregator.trend(polls).to_dict()}")

    section("3. 인구통계 회귀 모델 (자치구 deviation)")
    fit = demographic_model.fit_district_deviation_model(panel)
    print(f"  학습 R² (보수 deviation): {fit['train_r2_cons']:.3f}")
    print(f"  학습 R² (진보 deviation): {fit['train_r2_dem']:.3f}")
    district_pred = demographic_model.predict_district_shares(
        panel, fit, citywide=poll_agg["decided_only"]
    )
    demo_city = demographic_model.aggregate_to_city(district_pred, panel)
    print(f"  자치구 예측 → 인구가중 시 평균: {demo_city}")

    section("4. 직전선거 추세 (2018→2022 절반 외삽)")
    prior = ensemble.prior_trend_estimate(panel)
    print(f"  추세 기반 추정: {prior}")

    section("5. 앙상블 (여론 60% + 인구통계 30% + 추세 10%)")
    blend = ensemble.blend_citywide(poll_agg["decided_only"], demo_city, prior)
    print(f"  최종 예측 득표율: {blend}")

    win_prob = ensemble.monte_carlo_simulation(blend, n=10000, sigma_pp=2.5)
    print(f"  Monte Carlo 승률 (n=10000, σ=2.5%p): {win_prob}")

    result = ensemble.winner(blend, candidates)
    section("6. 최종 예측")
    print(f"  ★ 당선 예측: {result['winner_candidate']} ({result['winner_party']})")
    print(f"     예상 득표율: {result['winner_share']}%")
    print(f"     2위: {result['runner_up_candidate']} ({result['runner_up_share']}%)")
    print(f"     격차: {result['margin_pp']}%p")
    print(f"     신뢰도: {result['confidence']}")

    section("7. 시각화 저장")
    p1 = visualize.plot_district_predictions(district_pred)
    p2 = visualize.plot_poll_trend(polls)
    p3 = visualize.plot_final_distribution(blend, win_prob)
    print(f"  자치구별 격차도: {p1}")
    print(f"  여론조사 추세선: {p2}")
    print(f"  최종 분포·승률: {p3}")

    out_json = Path(__file__).parent / "output" / "prediction_summary.json"
    summary = {
        "election": cands_meta["election"],
        "candidates": candidates,
        "poll_aggregate": poll_agg,
        "demographic_city": demo_city,
        "prior_trend": prior,
        "blend": blend,
        "win_probability": win_prob,
        "winner": result,
    }
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  요약 JSON: {out_json}")

    section("8. 자치구별 예측 (인구가중 정렬)")
    show = district_pred.copy()
    show["margin_C-D"] = (show["conservative"] - show["democratic"]).round(2)
    show = show.sort_values("margin_C-D", ascending=False)
    print(show.to_string())


if __name__ == "__main__":
    main()
