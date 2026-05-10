"""자치구 인구통계 → 진영 득표율 회귀 모델.

학습:
  - 2018 결과 + 2022 결과를 둘 다 학습 (시계열 변화는 시 평균 정렬로 흡수)
예측:
  - 시 평균 지지율(여론조사 추정)을 anchor 로 두고,
    각 자치구의 인구통계 기반 deviation (구 - 시평균) 을 모델로 예측

이 방식은 "uniform swing" 대비, 인구통계로 자치구 편차를 학습한다는 점에서 향상.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

FEATURES = [
    "population",
    "elderly_ratio",
    "avg_income_million",
    "housing_price_100m",
    "single_household_ratio",
]


def _to_long(panel: pd.DataFrame, year: int) -> pd.DataFrame:
    cons = panel[f"conservative_{year}"]
    dem = panel[f"democratic_{year}"]
    rows = pd.DataFrame(
        {
            "district": panel.index,
            "year": year,
            "conservative": cons.values,
            "democratic": dem.values,
        }
    )
    rows = rows.merge(panel[FEATURES], left_on="district", right_index=True)
    return rows


def fit_district_deviation_model(panel: pd.DataFrame):
    """자치구별 (정당 득표율 - 그 해 평균) 을 인구통계로 회귀."""
    long_18 = _to_long(panel, 2018)
    long_22 = _to_long(panel, 2022)
    df = pd.concat([long_18, long_22], ignore_index=True)

    df["cons_dev"] = df.groupby("year")["conservative"].transform(lambda s: s - s.mean())
    df["dem_dev"] = df.groupby("year")["democratic"].transform(lambda s: s - s.mean())

    X = df[FEATURES].values
    scaler = StandardScaler().fit(X)
    Xs = scaler.transform(X)

    model_cons = RidgeCV(alphas=[0.1, 1.0, 10.0]).fit(Xs, df["cons_dev"].values)
    model_dem = RidgeCV(alphas=[0.1, 1.0, 10.0]).fit(Xs, df["dem_dev"].values)

    return {
        "scaler": scaler,
        "model_cons": model_cons,
        "model_dem": model_dem,
        "train_r2_cons": float(model_cons.score(Xs, df["cons_dev"].values)),
        "train_r2_dem": float(model_dem.score(Xs, df["dem_dev"].values)),
    }


def predict_district_shares(
    panel: pd.DataFrame,
    fit: dict,
    citywide: dict,
) -> pd.DataFrame:
    """citywide = {'conservative': 51.5, 'democratic': 41.7, 'centrist': 6.8}"""
    X = panel[FEATURES].values
    Xs = fit["scaler"].transform(X)
    cons_dev = fit["model_cons"].predict(Xs)
    dem_dev = fit["model_dem"].predict(Xs)

    cons_pred = citywide["conservative"] + cons_dev
    dem_pred = citywide["democratic"] + dem_dev
    centrist_anchor = citywide.get("centrist", 0.0)

    raw = pd.DataFrame(
        {
            "conservative": cons_pred,
            "democratic": dem_pred,
            "centrist": centrist_anchor,
        },
        index=panel.index,
    )
    raw = raw.clip(lower=0.5)
    raw = raw.div(raw.sum(axis=1), axis=0).mul(100).round(2)
    return raw


def aggregate_to_city(district_pred: pd.DataFrame, panel: pd.DataFrame) -> dict:
    """자치구별 예측을 인구 가중 합산하여 시 전체 득표율 산출."""
    pop = panel["population"]
    weights = pop / pop.sum()
    city = (district_pred.mul(weights, axis=0)).sum().round(2)
    return city.to_dict()
