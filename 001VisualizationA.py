from pathlib import Path
import textwrap

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# Normalization utilities
# ============================================================

def normalize_higher_is_better(series):
    """
    Min-max normalize a metric where higher values are better.

    Returns values in [0, 1], where 1 indicates the most favorable value.
    """
    series = pd.to_numeric(series, errors="coerce")

    min_val = series.min()
    max_val = series.max()

    if pd.isna(min_val) or pd.isna(max_val):
        return series

    if max_val == min_val:
        return pd.Series(1.0, index=series.index)

    return (series - min_val) / (max_val - min_val)


def normalize_lower_is_better(series):
    """
    Min-max normalize a metric where lower values are better.

    Returns values in [0, 1], where 1 indicates the most favorable value.
    """
    series = pd.to_numeric(series, errors="coerce")

    min_val = series.min()
    max_val = series.max()

    if pd.isna(min_val) or pd.isna(max_val):
        return series

    if max_val == min_val:
        return pd.Series(1.0, index=series.index)

    return 1.0 - ((series - min_val) / (max_val - min_val))


def wrap_label(label, width=18):
    """
    Wrap long model names for compact visualization.
    """
    return "\n".join(textwrap.wrap(str(label), width=width))


# ============================================================
# Main plotting function
# ============================================================

def plot_multi_criteria_heatmap(results_df, figure_dir):
    """
    Generate a normalized multi-criteria heatmap for model comparison.

    Rows correspond to evaluated models.
    Columns correspond to predictive, computational, and deployment-oriented criteria.

    All values are normalized to [0, 1]. Predictive metrics are normalized directly,
    while cost-oriented and rank-oriented metrics are inverted so that higher values
    consistently indicate more favorable behavior.
    """

    figure_dir = Path(figure_dir)
    figure_dir.mkdir(parents=True, exist_ok=True)

    if "Model" not in results_df.columns:
        raise ValueError("The input CSV must contain a 'Model' column.")

    # ------------------------------------------------------------
    # 1. Define metric groups and display labels
    # ------------------------------------------------------------

    predictive_map = {
        "Accuracy": "Acc.",
        "Macro Precision": "Macro\nPrec.",
        "Macro Recall": "Macro\nRec.",
        "Macro F1": "Macro\nF1",
        "Weighted Precision": "Wt.\nPrec.",
        "Weighted Recall": "Wt.\nRec.",
        "Weighted F1": "Wt.\nF1",
    }

    computational_map = {
        "Training Time (s)": "Train\nTime",
        "Inference Time (s)": "Infer\nTime",
        "Inference Time / Doc (ms)": "Latency",
        "Model Size (MB)": "Size",
        "Peak Memory (MB)": "Memory",
        "Number of Parameters": "Params",
    }

    deployment_map = {
        "Cost Rank": "Cost\nRank",
        "Lightweightness Rank": "Light-\nweight",
        "Deployability Rank": "Deploy-\nable",
    }

    pred_cols = [c for c in predictive_map if c in results_df.columns]
    comp_cols = [c for c in computational_map if c in results_df.columns]
    deploy_cols = [c for c in deployment_map if c in results_df.columns]

    selected_cols = pred_cols + comp_cols + deploy_cols

    if not selected_cols:
        raise ValueError("No valid metric columns found for the heatmap.")

    # ------------------------------------------------------------
    # 2. Prepare data
    # ------------------------------------------------------------

    plot_df = results_df[["Model"] + selected_cols].copy()

    for col in selected_cols:
        plot_df[col] = pd.to_numeric(plot_df[col], errors="coerce")

    plot_df = plot_df.dropna(subset=selected_cols).reset_index(drop=True)

    if plot_df.empty:
        raise ValueError("No valid rows available after removing missing values.")

    # Sort models by Macro F1 when available
    if "Macro F1" in plot_df.columns:
        plot_df = plot_df.sort_values(
            by="Macro F1",
            ascending=False
        ).reset_index(drop=True)

    # ------------------------------------------------------------
    # 3. Convert internal model identifiers into paper-style labels
    # ------------------------------------------------------------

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
    plot_df["Model"] = plot_df["Model"].replace(model_label_map)
    plot_df["Model"] = plot_df["Model"].apply(lambda x: wrap_label(x, width=20))

    # ------------------------------------------------------------
    # 4. Normalize all criteria
    # ------------------------------------------------------------

    normalized_df = pd.DataFrame()
    normalized_df["Model"] = plot_df["Model"]

    for col in pred_cols:
        normalized_df[col] = normalize_higher_is_better(plot_df[col])

    for col in comp_cols:
        normalized_df[col] = normalize_lower_is_better(plot_df[col])

    for col in deploy_cols:
        normalized_df[col] = normalize_lower_is_better(plot_df[col])

    rename_map = {
        **predictive_map,
        **computational_map,
        **deployment_map,
    }

    heatmap_df = normalized_df.set_index("Model").rename(columns=rename_map)

    # ------------------------------------------------------------
    # 5. Plot heatmap
    # ------------------------------------------------------------

    plt.rcParams["font.family"] = "serif"
    plt.rcParams["text.usetex"] = False

    n_models = heatmap_df.shape[0]
    n_metrics = heatmap_df.shape[1]

    fig_width = max(8.5, n_metrics * 0.58)
    fig_height = max(3.8, n_models * 0.50)

    fig, ax = plt.subplots(figsize=(fig_width, fig_height))

    matrix = heatmap_df.values

    im = ax.imshow(
        matrix,
        aspect="auto",
        vmin=0,
        vmax=1,
        cmap="YlGnBu"
    )

    # ------------------------------------------------------------
    # 6. Axis labels and grid
    # ------------------------------------------------------------

    ax.set_xticks(np.arange(n_metrics))
    ax.set_xticklabels(
        heatmap_df.columns,
        rotation=0,
        ha="center",
        fontsize=8
    )

    ax.set_yticks(np.arange(n_models))
    ax.set_yticklabels(
        heatmap_df.index,
        fontsize=8
    )

    ax.set_xticks(np.arange(n_metrics) - 0.5, minor=True)
    ax.set_yticks(np.arange(n_models) - 0.5, minor=True)

    ax.grid(
        which="minor",
        color="white",
        linestyle="-",
        linewidth=1.2
    )

    ax.tick_params(
        which="minor",
        bottom=False,
        left=False
    )

    ax.tick_params(
        axis="both",
        which="major",
        length=0
    )

    for spine in ["top", "right", "left", "bottom"]:
        ax.spines[spine].set_visible(False)

    # ------------------------------------------------------------
    # 7. Add group separators
    # ------------------------------------------------------------

    current_idx = 0
    metric_groups = [pred_cols, comp_cols, deploy_cols]

    for group in metric_groups[:-1]:
        if group:
            current_idx += len(group)
            ax.axvline(
                x=current_idx - 0.5,
                color="black",
                linestyle="-",
                linewidth=1.4
            )

    # ------------------------------------------------------------
    # 8. Annotate normalized scores
    # ------------------------------------------------------------

    for i in range(n_models):
        for j in range(n_metrics):
            value = matrix[i, j]

            if pd.isna(value):
                label = ""
                text_color = "black"
            else:
                label = f"{value:.2f}"
                text_color = "white" if value > 0.75 else "black"

            ax.text(
                j,
                i,
                label,
                ha="center",
                va="center",
                fontsize=7,
                color=text_color
            )

    # ------------------------------------------------------------
    # 9. Colorbar
    # ------------------------------------------------------------

    cbar = fig.colorbar(
        im,
        ax=ax,
        pad=0.015,
        shrink=0.85,
        aspect=25
    )

    cbar.set_label(
        "Normalized score",
        fontsize=8,
        labelpad=6
    )

    cbar.ax.tick_params(labelsize=7)
    cbar.outline.set_visible(False)

    # No internal title because the LaTeX caption should describe the figure.
    plt.tight_layout()

    # ------------------------------------------------------------
    # 10. Save outputs
    # ------------------------------------------------------------

    pdf_output_path = figure_dir / "001VisualizationA_multi_criteria_heatmap.pdf"
    png_output_path = figure_dir / "001VisualizationA_multi_criteria_heatmap.png"
    csv_output_path = figure_dir / "001VisualizationA_multi_criteria_heatmap_values.csv"

    plt.savefig(pdf_output_path, bbox_inches="tight")
    plt.savefig(png_output_path, dpi=300, bbox_inches="tight")
    plt.close()

    heatmap_df.to_csv(csv_output_path)

    print(f"Saved heatmap PDF to: {pdf_output_path}")
    print(f"Saved heatmap PNG to: {png_output_path}")
    print(f"Saved normalized values to: {csv_output_path}")


# ============================================================
# Script entry point
# ============================================================

def main():
    BASE_DIR = Path(r"C:\PythonProjects\ArabicTextClassification")

    results_path = BASE_DIR / "classification_results_summary.csv"
    figure_dir = BASE_DIR / "figures" / "001VisualizationA"

    if not results_path.exists():
        raise FileNotFoundError(
            f"Results file not found:\n{results_path}\n\n"
            "Make sure classification_results_summary.csv is located in the target folder."
        )

    results_df = pd.read_csv(results_path)

    plot_multi_criteria_heatmap(
        results_df=results_df,
        figure_dir=figure_dir
    )


if __name__ == "__main__":
    main()