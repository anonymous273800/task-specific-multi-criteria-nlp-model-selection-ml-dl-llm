from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# Model label mapping
# ============================================================

# model_label_map = {
#     "SVM_RBF_TFIDF": "RBF-SVM",
#     "Linear_SVM_TFIDF": "Linear SVM",
#     "Logistic_Regression_TFIDF": "Logistic\nRegression",
#     "Naive_Bayes_TFIDF": "Naive\nBayes",
#     "DNN": "DNN",
#     "CNN-LSTM": "CNN-LSTM",
#     "Pretrained_Embeddings_LogReg": "MiniLM\nEncoder",
#     "GPT2_Medium_FineTuned": "GPT-2\nMedium",
# }

model_label_map = {
    "SVM_RBF_TFIDF": "RBF-SVM",
    "Linear_SVM_TFIDF": "Linear SVM",
    "Logistic_Regression_TFIDF": "Logistic\nRegression",
    "Naive_Bayes_TFIDF": "Naive\nBayes",
    "DNN": "DNN",
    "CNN-LSTM": "CNN-LSTM",
    "Pretrained_Embeddings_LogReg": "MiniLM\nEncoder",
    "AraBERT_FineTuned": "AraBERT",
    "GPT2_Medium_FineTuned": "GPT-2\nMedium",
}


# ============================================================
# Color mapping
# Classical models use blue shades
# ============================================================

# model_color_map = {
#     "SVM_RBF_TFIDF": "#08306B",
#     "Linear_SVM_TFIDF": "#2171B5",
#     "Logistic_Regression_TFIDF": "#6BAED6",
#     "Naive_Bayes_TFIDF": "#C6DBEF",
#
#     "DNN": "#756BB1",
#     "CNN-LSTM": "#9E9AC8",
#     "Pretrained_Embeddings_LogReg": "#31A354",
#     "GPT2_Medium_FineTuned": "#E6550D",
# }

model_color_map = {
    "SVM_RBF_TFIDF": "#08306B",
    "Linear_SVM_TFIDF": "#2171B5",
    "Logistic_Regression_TFIDF": "#6BAED6",
    "Naive_Bayes_TFIDF": "#C6DBEF",

    "DNN": "#756BB1",
    "CNN-LSTM": "#9E9AC8",

    "Pretrained_Embeddings_LogReg": "#31A354",
    "AraBERT_FineTuned": "#238B45",

    "GPT2_Medium_FineTuned": "#E6550D",
}


# ============================================================
# Data preparation
# ============================================================

def prepare_dataframe(results_df):
    required_cols = [
        "Model",
        "Macro F1",
        "Inference Time / Doc (ms)",
        "Training Time (s)",
        "Model Size (MB)",
    ]

    missing_cols = [c for c in required_cols if c not in results_df.columns]

    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    plot_df = results_df[required_cols].copy()

    numeric_cols = [
        "Macro F1",
        "Inference Time / Doc (ms)",
        "Training Time (s)",
        "Model Size (MB)",
    ]

    for col in numeric_cols:
        plot_df[col] = pd.to_numeric(plot_df[col], errors="coerce")

    plot_df = plot_df.dropna(subset=numeric_cols).reset_index(drop=True)

    if plot_df.empty:
        raise ValueError("No valid rows available for plotting.")

    plot_df["Display Model"] = plot_df["Model"].map(model_label_map).fillna(plot_df["Model"])
    plot_df["Color"] = plot_df["Model"].map(model_color_map).fillna("#666666")

    return plot_df


# ============================================================
# Value formatting
# ============================================================

def format_value(value, metric_col):
    if metric_col == "Macro F1":
        return f"{value:.4f}"

    if value >= 1000:
        return f"{value:.0f}"

    if value >= 100:
        return f"{value:.1f}"

    if value >= 10:
        return f"{value:.1f}"

    return f"{value:.2f}"


# ============================================================
# Add one subplot
# ============================================================

def add_bar_subplot(
    ax,
    plot_df,
    metric_col,
    y_label,
    title,
    sort_ascending,
    log_y=False,
    zoom_macro_f1=False,
):
    df = plot_df.sort_values(metric_col, ascending=sort_ascending).reset_index(drop=True)

    x = np.arange(len(df))

    bars = ax.bar(
        x,
        df[metric_col],
        color=df["Color"],
        edgecolor="black",
        linewidth=0.6,
        width=0.72,
    )

    ax.set_xticks(x)
    ax.set_xticklabels(df["Display Model"], fontsize=7)

    ax.set_ylabel(y_label, fontsize=9)
    ax.set_title(title, fontsize=10, fontweight="bold")

    if log_y:
        ax.set_yscale("log")

    # Zoom only for Macro F1 to reveal small differences.
    # This avoids the misleading visual effect where all bars look identical.
    if zoom_macro_f1:
        y_min = df[metric_col].min()
        y_max = df[metric_col].max()

        margin = (y_max - y_min) * 0.30

        if margin == 0:
            margin = 0.01

        lower_bound = max(0.0, y_min - margin)
        upper_bound = min(1.0, y_max + margin)

        ax.set_ylim(lower_bound, upper_bound)

        # Add a small note inside the panel to make clear that this panel is zoomed.
        ax.text(
            0.02,
            0.96,
            "Zoomed y-axis",
            transform=ax.transAxes,
            fontsize=7,
            va="top",
            ha="left",
        )

    ax.tick_params(axis="y", labelsize=8)

    ax.grid(
        axis="y",
        linestyle="--",
        linewidth=0.5,
        alpha=0.45,
    )

    ax.set_axisbelow(True)

    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)

    for bar in bars:
        height = bar.get_height()
        label = format_value(height, metric_col)

        ax.annotate(
            label,
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=6.5,
        )


# ============================================================
# Main visualization
# ============================================================

def plot_2x2_model_comparison(results_df, figure_dir):
    figure_dir = Path(figure_dir)
    figure_dir.mkdir(parents=True, exist_ok=True)

    plot_df = prepare_dataframe(results_df)

    plt.rcParams["font.family"] = "serif"
    plt.rcParams["text.usetex"] = False

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    # ------------------------------------------------------------
    # Plot 1: Predictive performance
    # ------------------------------------------------------------

    add_bar_subplot(
        ax=axes[0, 0],
        plot_df=plot_df,
        metric_col="Macro F1",
        y_label="Macro F1",
        title="Predictive Performance",
        sort_ascending=False,
        log_y=False,
        zoom_macro_f1=True,
    )

    # ------------------------------------------------------------
    # Plot 2: Inference latency
    # ------------------------------------------------------------

    add_bar_subplot(
        ax=axes[0, 1],
        plot_df=plot_df,
        metric_col="Inference Time / Doc (ms)",
        y_label="Inference Time per Document (ms)",
        title="Inference Latency",
        sort_ascending=True,
        log_y=True,
        zoom_macro_f1=False,
    )

    # ------------------------------------------------------------
    # Plot 3: Training cost
    # ------------------------------------------------------------

    add_bar_subplot(
        ax=axes[1, 0],
        plot_df=plot_df,
        metric_col="Training Time (s)",
        y_label="Training Time (s)",
        title="Training Cost",
        sort_ascending=True,
        log_y=True,
        zoom_macro_f1=False,
    )

    # ------------------------------------------------------------
    # Plot 4: Model size
    # ------------------------------------------------------------

    add_bar_subplot(
        ax=axes[1, 1],
        plot_df=plot_df,
        metric_col="Model Size (MB)",
        y_label="Model Size (MB)",
        title="Model Size",
        sort_ascending=True,
        log_y=True,
        zoom_macro_f1=False,
    )

    plt.tight_layout()

    output_png = figure_dir / "003VisualizationC.png"
    output_pdf = figure_dir / "003VisualizationC.pdf"
    output_csv = figure_dir / "003VisualizationC.csv"

    plt.savefig(output_png, dpi=300, bbox_inches="tight")
    plt.savefig(output_pdf, bbox_inches="tight")
    plt.close()

    plot_df.to_csv(output_csv, index=False)

    print(f"Saved PNG figure to: {output_png}")
    print(f"Saved PDF figure to: {output_pdf}")
    print(f"Saved plotting data to: {output_csv}")


# ============================================================
# Script entry point
# ============================================================

def main():
    BASE_DIR = Path(r"C:\PythonProjects\ArabicTextClassification")

    results_path = BASE_DIR / "classification_results_summary.csv"
    figure_dir = BASE_DIR / "figures" / "003VisualizationC"

    if not results_path.exists():
        raise FileNotFoundError(
            f"Results file not found:\n{results_path}\n\n"
            "Make sure classification_results_summary.csv is located in the target folder."
        )

    results_df = pd.read_csv(results_path)

    plot_2x2_model_comparison(
        results_df=results_df,
        figure_dir=figure_dir,
    )


if __name__ == "__main__":
    main()