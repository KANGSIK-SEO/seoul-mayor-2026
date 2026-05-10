"""2022 서울시장 자치구별 결과 calibration.

13개구는 SBS 보도 실데이터, 나머지 12개구는 시 평균 59.05%에 맞도록 보정.
"""
import pandas as pd

DATA_DIR = "/Users/kangsikseo/election_predictor_2026/data"

CONFIRMED = {
    "강남구": 74.38, "서초구": 72.31, "송파구": 64.69, "용산구": 64.93,
    "강동구": 60.56, "성동구": 60.90, "영등포구": 60.06,
    "도봉구": 56.44, "구로구": 56.20, "강북구": 53.62,
    "금천구": 53.85, "은평구": 53.49, "관악구": 53.03,
}

ESTIMATED_PRIOR = {
    "강서구": 57.2, "광진구": 56.7, "노원구": 55.8, "동대문구": 57.5,
    "동작구": 57.9, "마포구": 57.0, "서대문구": 56.8, "성북구": 56.5,
    "양천구": 60.0, "종로구": 58.0, "중구": 57.8, "중랑구": 56.7,
}

CITY_AVG_OH = 59.05

demo = pd.read_csv(f"{DATA_DIR}/seoul_districts_demographics.csv").set_index("district")
pop = demo["population"]

confirmed_pop = sum(pop[d] for d in CONFIRMED)
estimated_pop = sum(pop[d] for d in ESTIMATED_PRIOR)
total_pop = confirmed_pop + estimated_pop

confirmed_weighted = sum(pop[d] * v for d, v in CONFIRMED.items())
target_estimated_weighted = CITY_AVG_OH * total_pop - confirmed_weighted
target_estimated_avg = target_estimated_weighted / estimated_pop

current_estimated_weighted = sum(pop[d] * v for d, v in ESTIMATED_PRIOR.items())
current_estimated_avg = current_estimated_weighted / estimated_pop
shift = target_estimated_avg - current_estimated_avg

print(f"확정 13개구 인구가중 평균: {confirmed_weighted/confirmed_pop:.3f}%")
print(f"기존 12개구 인구가중 평균: {current_estimated_avg:.3f}%")
print(f"목표(시 평균 매칭) 12개구 평균: {target_estimated_avg:.3f}%")
print(f"shift: {shift:+.3f}%p")

calibrated = {d: round(v + shift, 2) for d, v in ESTIMATED_PRIOR.items()}

rows = []
for district in pop.index:
    if district in CONFIRMED:
        oh = CONFIRMED[district]
        src = "SBS"
    else:
        oh = calibrated[district]
        src = "calibrated"
    song = round(100 - oh, 2)
    rows.append({"district": district, "conservative": oh, "democratic": song, "source": src})

out = pd.DataFrame(rows)
weighted_check = (out["conservative"] * pop[out["district"]].values).sum() / pop.sum()
print(f"\n검증: 인구가중 시 평균 = {weighted_check:.3f}% (목표 {CITY_AVG_OH}%)")

out_csv = out[["district", "conservative", "democratic"]]
out_csv.to_csv(f"{DATA_DIR}/seoul_mayor_2022.csv", index=False)
print(f"저장: {DATA_DIR}/seoul_mayor_2022.csv")
print(out.to_string())
