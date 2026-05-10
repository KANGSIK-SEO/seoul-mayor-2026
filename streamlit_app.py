"""서울시장 2026 선거 예측 - Streamlit 웹앱."""
from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

import matplotlib
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src import data_loader, demographic_model, ensemble, poll_aggregator, visualize

matplotlib.rcParams["font.family"] = ["AppleGothic", "Apple SD Gothic Neo", "NanumGothic", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

st.set_page_config(
    page_title="서울시장 2026 선거 예측",
    page_icon=":bar_chart:",
    layout="wide",
)


@st.cache_data(ttl=3600)
def run_pipeline():
    cands_meta = data_loader.load_candidates()
    election_date = cands_meta["election"]["date"]
    candidates = cands_meta["candidates"]
    panel = data_loader.build_district_panel()
    polls = data_loader.load_polls()

    poll_agg = poll_aggregator.aggregate(polls, election_date)
    fit = demographic_model.fit_district_deviation_model(panel)
    district_pred = demographic_model.predict_district_shares(panel, fit, citywide=poll_agg["decided_only"])
    demo_city = demographic_model.aggregate_to_city(district_pred, panel)
    prior = ensemble.prior_trend_estimate(panel)
    blend = ensemble.blend_citywide(poll_agg["decided_only"], demo_city, prior)
    win_prob = ensemble.monte_carlo_simulation(blend, n=10000, sigma_pp=2.5)
    result = ensemble.winner(blend, candidates)

    return {
        "meta": cands_meta,
        "candidates": candidates,
        "panel": panel,
        "polls": polls,
        "poll_agg": poll_agg,
        "fit": fit,
        "district_pred": district_pred,
        "demo_city": demo_city,
        "prior": prior,
        "blend": blend,
        "win_prob": win_prob,
        "result": result,
    }


R = run_pipeline()
meta = R["meta"]
result = R["result"]
blend = R["blend"]

st.title("🗳️ 서울시장 2026 선거 예측 대시보드")
st.caption(f"{meta['election']['name']} · 투표일 {meta['election']['date']}")

election_dt = pd.Timestamp(meta["election"]["date"]).date()
days_left = (election_dt - date.today()).days
if days_left > 0:
    st.info(f"📅 투표일까지 D-{days_left}")
elif days_left == 0:
    st.success("📅 오늘이 투표일입니다")
else:
    st.warning(f"📅 투표일 이후 {-days_left}일 경과")

st.divider()

st.subheader("🏆 최종 예측")
c1, c2, c3, c4 = st.columns(4)
c1.metric("당선 예측", result["winner_candidate"], f"{result['winner_party']}")
c2.metric("예상 득표율", f"{result['winner_share']}%", f"{result['margin_pp']:+.2f}%p")
c3.metric("2위", result["runner_up_candidate"], f"{result['runner_up_share']}%")
c4.metric("신뢰도", result["confidence"])

prob_winner = R["win_prob"].get(result["winner_bloc"], 0)
st.progress(min(int(prob_winner), 100), text=f"Monte Carlo 승률: {prob_winner}% (10,000회 시뮬레이션, σ=2.5%p)")

st.divider()

left, right = st.columns([1, 1])

with left:
    st.subheader("📊 진영별 최종 득표율")
    blend_df = pd.DataFrame(
        {"진영": ["보수 (오세훈)", "진보 (정원오)", "중도/기타"], "득표율(%)": [blend["conservative"], blend["democratic"], blend["centrist"]]}
    )
    st.bar_chart(blend_df.set_index("진영"), color="#4c78a8", height=300)

with right:
    st.subheader("🎲 Monte Carlo 승률")
    win_df = pd.DataFrame(
        {"진영": ["보수", "진보", "중도/기타"], "승률(%)": [R["win_prob"]["conservative"], R["win_prob"]["democratic"], R["win_prob"]["centrist"]]}
    )
    st.bar_chart(win_df.set_index("진영"), color="#e45756", height=300)

st.divider()

st.subheader("📈 여론조사 추세 (실데이터 4건)")
polls = R["polls"].copy()
polls_display = polls.set_index("poll_date")[["conservative", "democratic"]]
polls_display.columns = ["보수 (오세훈)", "진보 (정원오)"]
st.line_chart(polls_display, height=320)

with st.expander("📋 여론조사 원본 데이터"):
    show_polls = polls.copy()
    show_polls["poll_date"] = show_polls["poll_date"].dt.strftime("%Y-%m-%d")
    show_polls.columns = ["조사일", "조사기관", "표본수", "보수(오세훈)%", "진보(정원오)%", "중도%", "미정%"]
    st.dataframe(show_polls, use_container_width=True, hide_index=True)

st.divider()

st.subheader("🗺️ 자치구별 예측")
dp = R["district_pred"].copy()
dp["격차(보수-진보, %p)"] = (dp["conservative"] - dp["democratic"]).round(2)
dp = dp.sort_values("격차(보수-진보, %p)", ascending=False)
dp.columns = ["보수 득표율(%)", "진보 득표율(%)", "중도(%)", "격차(보수-진보, %p)"]

l, r = st.columns([1, 1])
with l:
    st.markdown("**보수 우세 동네 (강남 3구만)**")
    st.dataframe(dp.head(5), use_container_width=True)
with r:
    st.markdown("**진보 압도 동네 TOP 5**")
    st.dataframe(dp.tail(5).iloc[::-1], use_container_width=True)

with st.expander("🗂️ 25개 자치구 전체 표"):
    st.dataframe(dp, use_container_width=True)

st.divider()

with st.sidebar:
    st.header("📚 모델·데이터")
    st.markdown(
        """
        ### 앙상블 가중치
        - 여론조사 가중평균 **60%**
        - 인구통계 회귀 **30%**
        - 2022 결과 anchor **10%**

        ### 여론조사 집계
        - 최신성 가중치 (반감기 14일)
        - 표본수 √n 가중치

        ### 인구통계 모델
        - RidgeCV 회귀
        - 5개 변수: 인구·고령자비율·소득·주택값·1인가구
        - R² ≈ 0.80 (보수), 0.82 (진보)

        ### 시뮬레이션
        - Monte Carlo n=10,000
        - σ = ±2.5%p
        """
    )

    st.divider()

    st.header("🔗 데이터 출처")
    st.markdown(
        """
        - **인구**: [위키피디아 서울 행정구역](https://ko.wikipedia.org/wiki/서울특별시의_행정_구역)
        - **2022 자치구별 결과** (13구): [SBS 뉴스](https://news.sbs.co.kr/news/endPage.do?news_id=N1006772805)
        - **여론조사 ① 12/22**: [문화일보 (여론조사공정)](https://www.munhwa.com/article/11556464)
        - **여론조사 ② 2/13**: [MBC (한국리서치)](https://imnews.imbc.com/news/2026/politics/article/6801176_36911.html)
        - **여론조사 ③ 4/29**: [MBC (코리아리서치)](https://imnews.imbc.com/news/2026/politics/article/6819190_36911.html)
        - **여론조사 ④ 5/5**: [스트레이트뉴스 (조원C&AI)](https://www.straightnews.co.kr/news/articleView.html?idxno=301726)
        """
    )

    st.divider()
    st.caption("⚠️ 이 모델은 공개된 여론조사·통계를 활용한 학습용 예측이며, 실제 결과를 보장하지 않습니다.")
    st.caption("Made with 🤖 Claude Code")
