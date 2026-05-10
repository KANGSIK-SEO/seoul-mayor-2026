"""시각화: 자치구별 진영 우세 막대그래프 + 여론조사 추세선."""
from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd

matplotlib.rcParams["font.family"] = ["AppleGothic", "Apple SD Gothic Neo", "Arial Unicode MS"]
matplotlib.rcParams["axes.unicode_minus"] = False

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "output"


def plot_district_predictions(district_pred: pd.DataFrame, save_name: str = "districts.png"):
    df = district_pred.copy()
    df["margin"] = df["conservative"] - df["democratic"]
    df = df.sort_values("margin")
    fig, ax = plt.subplots(figsize=(10, 9))
    colors = ["#1f77b4" if m < 0 else "#d62728" for m in df["margin"]]
    ax.barh(df.index, df["margin"], color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_title("자치구별 보수-진보 격차 예측 (2026)\n양수=보수 우세, 음수=진보 우세")
    ax.set_xlabel("격차 (%p)")
    fig.tight_layout()
    out = OUTPUT_DIR / save_name
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out


def plot_poll_trend(polls: pd.DataFrame, save_name: str = "poll_trend.png"):
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(polls["poll_date"], polls["conservative"], "o-", color="#d62728", label="보수")
    ax.plot(polls["poll_date"], polls["democratic"], "s-", color="#1f77b4", label="진보")
    ax.plot(polls["poll_date"], polls["centrist"], "^-", color="#2ca02c", label="중도")
    ax.set_title("여론조사 추세")
    ax.set_xlabel("조사일")
    ax.set_ylabel("지지율 (%)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.autofmt_xdate()
    fig.tight_layout()
    out = OUTPUT_DIR / save_name
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out


def plot_final_distribution(blend: dict, win_prob: dict, save_name: str = "final.png"):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    parties_kr = {"conservative": "보수", "democratic": "진보", "centrist": "중도"}
    color_map = {"conservative": "#d62728", "democratic": "#1f77b4", "centrist": "#2ca02c"}

    labels = [parties_kr[k] for k in blend]
    colors = [color_map[k] for k in blend]
    axes[0].bar(labels, list(blend.values()), color=colors)
    axes[0].set_title("최종 예측 득표율 (%)")
    axes[0].set_ylim(0, max(blend.values()) * 1.25)
    for i, v in enumerate(blend.values()):
        axes[0].text(i, v + 0.5, f"{v:.1f}%", ha="center", fontsize=11, fontweight="bold")

    win_labels = [parties_kr[k] for k in win_prob]
    win_colors = [color_map[k] for k in win_prob]
    axes[1].bar(win_labels, list(win_prob.values()), color=win_colors)
    axes[1].set_title("Monte Carlo 승률 (%)")
    axes[1].set_ylim(0, 100)
    for i, v in enumerate(win_prob.values()):
        axes[1].text(i, v + 1, f"{v:.1f}%", ha="center", fontsize=11, fontweight="bold")

    fig.tight_layout()
    out = OUTPUT_DIR / save_name
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out
