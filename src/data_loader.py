"""데이터 로더 - 열린데이터광장(data.seoul.go.kr) API + 로컬 CSV.

API 호출은 환경변수 SEOUL_OPEN_API_KEY 가 있을 때만 시도하고,
실패하거나 키가 없으면 로컬 CSV로 폴백한다.
"""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import requests
import yaml

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
SEOUL_API_BASE = "http://openapi.seoul.go.kr:8088"


def _api_key() -> str | None:
    return os.environ.get("SEOUL_OPEN_API_KEY")


def fetch_seoul_population_api(service: str = "SPOP_LOCAL_RESD_DONG") -> pd.DataFrame | None:
    """열린데이터광장 인구통계 API 호출. 키 없으면 None."""
    key = _api_key()
    if not key:
        return None
    url = f"{SEOUL_API_BASE}/{key}/json/{service}/1/100/"
    try:
        r = requests.get(url, timeout=10)
        r.raise_for_status()
        body = r.json()
        rows = body.get(service, {}).get("row", [])
        return pd.DataFrame(rows)
    except (requests.RequestException, ValueError) as e:
        print(f"[data_loader] 열린데이터광장 호출 실패: {e}. 로컬 CSV로 폴백.")
        return None


def load_demographics() -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / "seoul_districts_demographics.csv")
    df = df.set_index("district")
    return df


def load_election_2018() -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / "seoul_mayor_2018.csv").set_index("district")
    df.columns = [f"{c}_2018" for c in df.columns]
    return df


def load_election_2022() -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / "seoul_mayor_2022.csv").set_index("district")
    df.columns = [f"{c}_2022" for c in df.columns]
    return df


def load_polls() -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / "polls_2026.csv", parse_dates=["poll_date"])
    return df.sort_values("poll_date").reset_index(drop=True)


def load_candidates() -> dict:
    with open(DATA_DIR / "candidates.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_district_panel() -> pd.DataFrame:
    """자치구 단위 종합 패널 (인구통계 + 2018 + 2022)."""
    demo = load_demographics()
    e18 = load_election_2018()
    e22 = load_election_2022()
    panel = demo.join([e18, e22])
    return panel
