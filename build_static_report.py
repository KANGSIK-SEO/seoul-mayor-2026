"""GitHub Pages용 정적 HTML 보고서 빌드.

실행: python build_static_report.py
산출물: docs/index.html, docs/*.png
"""
from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src import data_loader, demographic_model, ensemble, poll_aggregator, visualize

ROOT = Path(__file__).resolve().parent
DOCS = ROOT / "docs"
DOCS.mkdir(exist_ok=True)

visualize.OUTPUT_DIR = DOCS


def build():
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

    visualize.plot_district_predictions(district_pred)
    visualize.plot_poll_trend(polls)
    visualize.plot_final_distribution(blend, win_prob)

    election_dt = pd.Timestamp(election_date).date()
    days_left = (election_dt - date.today()).days
    if days_left > 0:
        dday = f"D-{days_left}"
    elif days_left == 0:
        dday = "D-DAY"
    else:
        dday = f"D+{-days_left}"

    dp = district_pred.copy()
    dp["margin"] = (dp["conservative"] - dp["democratic"]).round(2)
    dp_sorted = dp.sort_values("margin", ascending=False)

    district_rows = "\n".join(
        f"<tr><td>{idx}</td><td>{r['conservative']:.2f}</td><td>{r['democratic']:.2f}</td>"
        f"<td class='{'cons' if r['margin']>0 else 'dem'}'>{r['margin']:+.2f}</td></tr>"
        for idx, r in dp_sorted.iterrows()
    )

    polls_rows = "\n".join(
        f"<tr><td>{r['poll_date'].strftime('%Y-%m-%d')}</td><td>{r['agency']}</td>"
        f"<td>{r['sample_size']:,}</td><td>{r['conservative']:.1f}</td><td>{r['democratic']:.1f}</td>"
        f"<td>{r['undecided']:.1f}</td></tr>"
        for _, r in polls.iterrows()
    )

    winner_color = "#d62728" if result["winner_bloc"] == "conservative" else "#1f77b4"

    html = f"""<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>서울시장 2026 선거 예측</title>
<meta property="og:title" content="서울시장 2026 선거 예측 대시보드">
<meta property="og:description" content="공공데이터 기반 앙상블 예측 — {result['winner_candidate']} 우세">
<style>
  :root {{
    --conservative: #d62728;
    --democratic: #1f77b4;
    --bg: #f7f8fa;
    --card: #ffffff;
    --text: #1a1a1a;
    --muted: #666;
    --border: #e0e3e8;
    --winner: {winner_color};
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Apple SD Gothic Neo", "Malgun Gothic", sans-serif;
    background: var(--bg); color: var(--text); line-height: 1.6;
  }}
  .container {{ max-width: 1100px; margin: 0 auto; padding: 24px; }}
  header {{ text-align: center; padding: 40px 16px 24px; }}
  h1 {{ margin: 0 0 8px; font-size: 32px; }}
  .subtitle {{ color: var(--muted); font-size: 14px; }}
  .dday {{
    display: inline-block; margin-top: 16px;
    background: var(--winner); color: #fff; padding: 8px 24px;
    border-radius: 999px; font-weight: 700; font-size: 18px;
  }}
  .winner-card {{
    background: var(--card); border-radius: 16px; padding: 32px;
    margin: 24px 0; box-shadow: 0 1px 4px rgba(0,0,0,0.06);
    border-top: 6px solid var(--winner);
  }}
  .winner-name {{ font-size: 36px; font-weight: 800; color: var(--winner); margin-bottom: 4px; }}
  .winner-party {{ color: var(--muted); margin-bottom: 16px; }}
  .metrics {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 16px; }}
  .metric {{ background: var(--bg); padding: 16px; border-radius: 8px; }}
  .metric-label {{ font-size: 12px; color: var(--muted); text-transform: uppercase; }}
  .metric-value {{ font-size: 24px; font-weight: 700; margin-top: 4px; }}
  section {{
    background: var(--card); border-radius: 16px; padding: 24px;
    margin: 16px 0; box-shadow: 0 1px 4px rgba(0,0,0,0.06);
  }}
  h2 {{ margin-top: 0; font-size: 20px; }}
  img.chart {{ width: 100%; height: auto; border-radius: 8px; display: block; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 14px; }}
  th, td {{ padding: 8px 10px; text-align: right; border-bottom: 1px solid var(--border); }}
  th:first-child, td:first-child {{ text-align: left; }}
  th {{ background: var(--bg); font-weight: 600; color: var(--muted); }}
  td.cons {{ color: var(--conservative); font-weight: 600; }}
  td.dem {{ color: var(--democratic); font-weight: 600; }}
  .scroll-table {{ max-height: 500px; overflow-y: auto; }}
  details {{ background: var(--bg); border-radius: 8px; padding: 12px 16px; margin: 12px 0; }}
  summary {{ cursor: pointer; font-weight: 600; }}
  .source-list {{ font-size: 14px; }}
  .source-list a {{ color: var(--democratic); text-decoration: none; }}
  .source-list a:hover {{ text-decoration: underline; }}
  .caveat {{ background: #fff8e1; border-left: 4px solid #f39c12; padding: 16px; border-radius: 8px; margin: 16px 0; }}
  footer {{ text-align: center; padding: 32px 16px; color: var(--muted); font-size: 12px; }}
  .grid-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }}
  @media (max-width: 720px) {{
    .grid-2 {{ grid-template-columns: 1fr; }}
    h1 {{ font-size: 24px; }}
    .winner-name {{ font-size: 28px; }}
  }}
</style>
</head>
<body>
<div class="container">

<header>
  <h1>🗳️ 서울시장 2026 선거 예측</h1>
  <div class="subtitle">{cands_meta['election']['name']} · 투표일 {election_date}</div>
  <div class="dday">{dday}</div>
</header>

<div class="winner-card">
  <div class="metric-label">당선 예측</div>
  <div class="winner-name">{result['winner_candidate']}</div>
  <div class="winner-party">{result['winner_party']} · {result['confidence']}</div>
  <div class="metrics">
    <div class="metric">
      <div class="metric-label">예상 득표율</div>
      <div class="metric-value">{result['winner_share']:.2f}%</div>
    </div>
    <div class="metric">
      <div class="metric-label">2위 ({result['runner_up_candidate']})</div>
      <div class="metric-value">{result['runner_up_share']:.2f}%</div>
    </div>
    <div class="metric">
      <div class="metric-label">격차</div>
      <div class="metric-value">{result['margin_pp']:+.2f}%p</div>
    </div>
    <div class="metric">
      <div class="metric-label">Monte Carlo 승률</div>
      <div class="metric-value">{win_prob[result['winner_bloc']]:.2f}%</div>
    </div>
  </div>
</div>

<section>
  <h2>📊 진영별 최종 득표율 · 승률</h2>
  <img class="chart" src="final.png" alt="최종 분포 및 Monte Carlo 승률">
</section>

<section>
  <h2>📈 여론조사 추세 (실데이터 4건)</h2>
  <img class="chart" src="poll_trend.png" alt="여론조사 추세선">
  <details>
    <summary>📋 여론조사 원본 데이터</summary>
    <table>
      <thead><tr><th>조사일</th><th>기관</th><th>표본수</th><th>보수(오)%</th><th>진보(정)%</th><th>미정%</th></tr></thead>
      <tbody>{polls_rows}</tbody>
    </table>
  </details>
</section>

<section>
  <h2>🗺️ 자치구별 보수-진보 격차</h2>
  <img class="chart" src="districts.png" alt="자치구별 격차도">
  <details>
    <summary>🗂️ 25개 자치구 전체 표 (펼치기)</summary>
    <div class="scroll-table">
      <table>
        <thead><tr><th>자치구</th><th>보수%</th><th>진보%</th><th>격차(%p)</th></tr></thead>
        <tbody>{district_rows}</tbody>
      </table>
    </div>
  </details>
</section>

<div class="grid-2">
  <section>
    <h2>📐 모델·방법론</h2>
    <p style="font-size: 14px; line-height: 1.7;">
      <b>앙상블 가중치</b><br>
      여론조사 60% + 인구통계 회귀 30% + 2022 결과 anchor 10%<br><br>
      <b>여론조사 집계</b><br>
      반감기 14일 최신성 가중치 × √n 표본수 가중치<br><br>
      <b>인구통계 모델</b><br>
      RidgeCV 회귀, 5변수 (인구·고령자·소득·주택·1인가구)<br>
      R² 0.80 (보수) / 0.82 (진보)<br><br>
      <b>시뮬레이션</b><br>
      Monte Carlo n=10,000, σ=±2.5%p
    </p>
  </section>

  <section>
    <h2>🔗 데이터 출처</h2>
    <div class="source-list">
      <p>
      • <b>인구</b>: <a href="https://ko.wikipedia.org/wiki/서울특별시의_행정_구역" target="_blank" rel="noopener">위키피디아 서울 행정구역</a><br>
      • <b>2022 자치구별 결과 (13구)</b>: <a href="https://news.sbs.co.kr/news/endPage.do?news_id=N1006772805" target="_blank" rel="noopener">SBS 뉴스</a><br>
      • <b>여론조사 ① 12/22</b>: <a href="https://www.munhwa.com/article/11556464" target="_blank" rel="noopener">문화일보 (여론조사공정)</a><br>
      • <b>여론조사 ② 2/13</b>: <a href="https://imnews.imbc.com/news/2026/politics/article/6801176_36911.html" target="_blank" rel="noopener">MBC (한국리서치)</a><br>
      • <b>여론조사 ③ 4/29</b>: <a href="https://imnews.imbc.com/news/2026/politics/article/6819190_36911.html" target="_blank" rel="noopener">MBC (코리아리서치)</a><br>
      • <b>여론조사 ④ 5/5</b>: <a href="https://www.straightnews.co.kr/news/articleView.html?idxno=301726" target="_blank" rel="noopener">스트레이트뉴스 (조원C&AI)</a>
      </p>
    </div>
  </section>
</div>

<div class="caveat">
  <b>⚠️ 한계 (정직한 caveat)</b><br>
  ① 자치구별 12개구는 SBS 13개구와 시 평균(59.05%) 매칭으로 calibrated 추정값<br>
  ② 인구통계 변수 중 4개(고령자·소득·주택·1인가구)는 추정값. 열린데이터광장 API 키 연결 권장<br>
  ③ 여론조사 4건 중 1건(12/22)은 다자조사. 양자/다자 혼합 편향 가능성<br>
  ④ 이 모델은 학습용·예측 보조 도구이며, 실제 결과를 보장하지 않습니다.
</div>

<footer>
  마지막 빌드: {date.today().strftime('%Y-%m-%d')} ·
  소스: <a href="https://github.com/KANGSIK-SEO/seoul-mayor-2026" target="_blank" rel="noopener">github.com/KANGSIK-SEO/seoul-mayor-2026</a>
  <br>Made with 🤖 Claude Code
</footer>

</div>
</body>
</html>"""

    (DOCS / "index.html").write_text(html, encoding="utf-8")
    summary = {
        "election": cands_meta["election"],
        "candidates": candidates,
        "blend": blend,
        "win_probability": win_prob,
        "winner": result,
        "build_date": date.today().isoformat(),
    }
    (DOCS / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (DOCS / ".nojekyll").touch()

    print("[build] docs/index.html ({} bytes)".format((DOCS / "index.html").stat().st_size))
    print("[build] PNG 3종, summary.json, .nojekyll 생성 완료")
    print("[build] 결과: {} 우세 ({:.2f}% vs {:.2f}%, 격차 {:+.2f}%p)".format(
        result["winner_candidate"], result["winner_share"], result["runner_up_share"], result["margin_pp"]
    ))


if __name__ == "__main__":
    build()
