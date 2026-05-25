from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def currency(value: float) -> str:
    if value >= 1_000_000:
        return f"${value / 1_000_000:.1f}M"
    return f"${value / 1_000:.0f}K"


def clean_feature_name(value: str) -> str:
    return (
        value.replace("numeric__", "")
        .replace("categorical__", "")
        .replace("_", " ")
        .title()
    )


def build_snapshot(reports_dir: Path, output: Path) -> None:
    metrics = json.loads((reports_dir / "metrics.json").read_text(encoding="utf-8"))
    importance = pd.read_csv(reports_dir / "feature_importance.csv").head(10)
    scored = pd.read_csv(reports_dir / "scored_customers.csv")
    queue = pd.read_csv(reports_dir / "retention_queue.csv")

    plt.style.use("seaborn-v0_8-whitegrid")
    fig = plt.figure(figsize=(18, 11), facecolor="#f8fafc")
    grid = fig.add_gridspec(3, 4, height_ratios=[0.72, 1.45, 1.2], hspace=0.58, wspace=0.72)

    title = fig.add_subplot(grid[0, :])
    title.axis("off")
    title.text(0.0, 0.78, "SaaS Churn Command Center", fontsize=28, weight="bold", color="#111827")
    title.text(
        0.0,
        0.36,
        "Predict churn, rank revenue at risk, and prescribe retention plays before renewal loss hits.",
        fontsize=13,
        color="#475569",
    )

    cards = [
        ("ROC-AUC", f"{metrics['roc_auc']:.3f}", "#2563eb"),
        ("Annual Revenue At Risk", currency(metrics["annual_revenue_at_risk"]), "#dc2626"),
        ("Expected Saved ARR", currency(metrics["expected_saved_arr"]), "#059669"),
        ("Customers In Save Queue", f"{metrics['retention_queue_size']:,}", "#7c3aed"),
    ]
    for index, (label, value, color) in enumerate(cards):
        ax = fig.add_subplot(grid[0, index])
        ax.axis("off")
        ax.text(0.02, -0.15, label, fontsize=10, color="#64748b", transform=ax.transAxes)
        ax.text(0.02, -0.55, value, fontsize=22, weight="bold", color=color, transform=ax.transAxes)

    ax_risk = fig.add_subplot(grid[1, :2])
    ax_risk.hist(scored["churn_probability"], bins=35, color="#2563eb", alpha=0.82)
    ax_risk.axvline(metrics["threshold"], color="#dc2626", linewidth=2.4, label="Action threshold")
    ax_risk.set_title("Customer Risk Distribution", loc="left", fontsize=14, weight="bold")
    ax_risk.set_xlabel("Predicted churn probability")
    ax_risk.set_ylabel("Customers")
    ax_risk.legend(frameon=False)

    ax_importance = fig.add_subplot(grid[1, 2:])
    top = importance.sort_values("importance")
    ax_importance.barh(top["feature"].map(clean_feature_name), top["importance"], color="#0f766e")
    ax_importance.set_title("Top Model Drivers", loc="left", fontsize=14, weight="bold")
    ax_importance.set_xlabel("Random forest importance")

    ax_play = fig.add_subplot(grid[2, :2])
    play_value = (
        queue.groupby("retention_play")["expected_saved_arr"].sum().sort_values(ascending=True).tail(6)
    )
    short_play_names = [
        value.split(":")[0].replace(" sprint", "").replace(" acceleration", "")
        for value in play_value.index
    ]
    ax_play.barh(short_play_names, play_value.values, color="#9333ea")
    ax_play.set_title("Where Retention Plays Recover ARR", loc="left", fontsize=14, weight="bold")
    ax_play.set_xlabel("Expected saved ARR")

    ax_table = fig.add_subplot(grid[2, 2:])
    ax_table.axis("off")
    top_accounts = queue[
        ["customer_id", "monthly_recurring_revenue", "churn_probability", "expected_revenue_at_risk"]
    ].head(8)
    table = ax_table.table(
        cellText=[
            [
                row.customer_id,
                currency(row.monthly_recurring_revenue * 12),
                f"{row.churn_probability:.0%}",
                currency(row.expected_revenue_at_risk),
            ]
            for row in top_accounts.itertuples()
        ],
        colLabels=["Customer", "ARR", "Risk", "ARR at risk"],
        cellLoc="left",
        colLoc="left",
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.65)
    ax_table.set_title("Highest Priority Accounts", loc="left", fontsize=14, weight="bold", pad=18)

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Create executive snapshot image.")
    parser.add_argument("--reports-dir", type=Path, default=Path("reports/churn_command_center"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/churn_command_center/figures/executive_snapshot.png"),
    )
    args = parser.parse_args()
    build_snapshot(args.reports_dir, args.output)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
