"""Create the README figures from results/stock_predictions.csv.

Usage:
    python scripts/plot_results.py
"""

from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"

MODELS = {
    "RF_Predictions": "Random Forest",
    "LR_Predictions": "Logistic Regression",
    "XGB_Predictions": "XGBoost",
}
COLORS = {"Random Forest": "#257de0", "Logistic Regression": "#f47230", "XGBoost": "#00b894"}
BENCHMARK = "#666666"
TEXT = "#191919"
MUTED = "#666666"
GRID = "#e5e5e5"


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_accuracy(df: pd.DataFrame):
    names = list(MODELS.values())
    acc = [(df[col] == df["Actual"]).mean() for col in MODELS]
    baseline = df["Actual"].mean()

    fig, ax = plt.subplots(figsize=(7, 3.2), dpi=200)
    y = range(len(names))[::-1]
    ax.axvline(0.5, color=MUTED, linewidth=1, linestyle=":")
    ax.text(0.5015, len(names) - 0.55, "Coin flip 50%", ha="left", fontsize=9, color=MUTED)
    ax.axvline(baseline, color=BENCHMARK, linewidth=1.5, linestyle="--")
    ax.text(baseline + 0.0015, len(names) - 0.55, f'"Always up" baseline {baseline:.1%}', ha="left",
            fontsize=9, color=MUTED)
    for yi, name, value in zip(y, names, acc):
        ax.hlines(yi, 0.45, value, color=GRID, linewidth=2)
        ax.plot(value, yi, "o", markersize=10, color=COLORS[name],
                markeredgecolor="white", markeredgewidth=2)
        ax.text(value + 0.0035, yi, f"{value:.1%}", ha="left", va="center", fontsize=9, color=TEXT,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})

    ax.set_yticks(list(y), names)
    ax.set_ylim(-0.6, len(names) - 0.2)
    ax.set_xlim(0.45, 0.60)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_title("Test accuracy, 2023: no model beats predicting \"up\" every day",
                 loc="left", fontsize=11, color=TEXT)
    style(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.spines["left"].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES / "accuracy_vs_baseline.png")
    plt.close(fig)


def plot_strategy_growth(df: pd.DataFrame):
    next_ret = df["Close"].pct_change().shift(-1).fillna(0)

    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=200)
    curves = {"Buy and hold": (1 + next_ret).cumprod()}
    for col, name in MODELS.items():
        curves[name] = (1 + next_ret * df[col]).cumprod()

    for name, curve in curves.items():
        color = BENCHMARK if name == "Buy and hold" else COLORS[name]
        style_kw = {"linestyle": "--"} if name == "Buy and hold" else {}
        ax.plot(df["Date"], curve, color=color, linewidth=2, label=name, **style_kw)
        final = curve.iloc[-1]
        ax.annotate(f"{name}  {final - 1:+.0%}", (df["Date"].iloc[-1], final),
                    xytext=(6, 0), textcoords="offset points", va="center",
                    fontsize=9, color=TEXT)

    ax.set_title("Growth of $1 in 2023: trading on each model's signal vs buy and hold",
                 loc="left", fontsize=11, color=TEXT)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"${v:.2f}"))
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 3, 5, 7, 9, 11]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    ax.legend(frameon=False, fontsize=9, loc="upper left", labelcolor=TEXT)
    style(ax)
    ax.margins(x=0)
    fig.tight_layout()
    fig.subplots_adjust(right=0.75)
    fig.savefig(FIGURES / "strategy_growth.png")
    plt.close(fig)


def main():
    df = pd.read_csv(RESULTS / "stock_predictions.csv", parse_dates=["Date"])
    FIGURES.mkdir(parents=True, exist_ok=True)
    plot_accuracy(df)
    plot_strategy_growth(df)
    print(f"Figures written to {FIGURES}")


if __name__ == "__main__":
    main()
