import json
import os
import matplotlib.pyplot as plt

# Output directory
METRICS_PATH = "reports/xgboost_metrics.json"
OUTPUT_DIR = "reports/evaluation_png"
os.makedirs(OUTPUT_DIR, exist_ok=True)

with open(METRICS_PATH, "r") as f:
    report_metrics = json.load(f)

# Evaluation metrics
metrics = [
    "Accuracy",
    "Macro Precision",
    "Macro Recall",
    "Macro F1-Score",
    "Weighted F1-Score"
]

scores = [
    report_metrics["accuracy"] * 100,
    report_metrics["macro_precision"] * 100,
    report_metrics["macro_recall"] * 100,
    report_metrics["macro_f1"] * 100,
    report_metrics["weighted_f1"] * 100,
]

# Create bar chart
plt.figure(figsize=(9, 5))

bars = plt.bar(
    metrics,
    scores,
    edgecolor="black",
    linewidth=1.2
)

# Add percentage labels
for bar, score in zip(bars, scores):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.15,
        f"{score:.2f}%",
        ha="center",
        va="bottom",
        fontsize=10
    )

# Chart formatting
plt.title(
    "Overall XGBoost Model Performance (70/10/20 Split)",
    fontsize=14,
    fontweight="bold"
)

plt.xlabel("Evaluation Metrics", fontsize=11)
plt.ylabel("Performance (%)", fontsize=11)

plt.ylim(min(90, min(scores) - 2), 100)
plt.xticks(rotation=15, ha="right")
plt.grid(axis="y", linestyle="--", alpha=0.4)

plt.tight_layout()

# Save chart
output_path = os.path.join(
    OUTPUT_DIR,
    "10_overall_model_performance_report.png"
)

plt.savefig(output_path, dpi=300, bbox_inches="tight")
plt.close()

print(f"Chart saved successfully: {output_path}")