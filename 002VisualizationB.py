from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def normalize_higher_is_better(series):
    series = pd.to_numeric(series, errors="coerce")

    min_val = series.min()
    max_val = series.max()

    if pd.isna(min_val) or pd.isna(max_val):
        return series

    if max_val == min_val:
        return pd.Series(1.0, index=series.index)

    return (series - min_val) / (max_val - min_val)


def normalize_lower_is_better(series):
    series = pd.to_numeric(series, errors="coerce")

    min_val = series.min()
    max_val = series.max()

    if pd.isna(min_val) or pd.isna(max_val):
        return series

    if max_val == min_val:
        return pd.Series(1.0, index=series.index)

    return 1.0 - ((series - min_val) / (max_val - min_val))


def plot_parallel_coordinates_model_profiles(results_df, figure_dir):
    """
    Parallel coordinates plot for multi-criteria model-selection analysis.

    Each model is represented as one line across many normalized criteria.
    All criteria are normalized so that higher values are better.
    """

    figure_dir = Path(figure_dir)
    figure_dir.mkdir(parents=True, exist_ok=True)

    if "Model" not in results_df.columns:
        raise ValueError("The input CSV must contain a 'Model' column.")

    if "Model Type" not in results_df.columns:
        results_df["Model Type"] = "Unknown"

    # -----------------------------
    # 1. Select criteria
    # -----------------------------
    predictive_cols = [
        "Accuracy",
        "Macro F1",
        "Weighted F1",
    ]

    operational_cost_cols = [
        "Training Time (s)",
        "Inference Time (s)",
        "Inference Time / Doc (ms)",
        "Model Size (MB)",
        "Peak Memory (MB)",
        "Number of Parameters",
    ]

    rank_cost_cols = [
        "Cost Rank",
        "Lightweightness Rank",
        "Deployability Rank",
    ]

    predictive_cols = [c for c in predictive_cols if c in results_df.columns]
    operational_cost_cols = [c for c in operational_cost_cols if c in results_df.columns]
    rank_cost_cols = [c for c in rank_cost_cols if c in results_df.columns]

    selected_cols = predictive_cols + operational_cost_cols + rank_cost_cols

    if not selected_cols:
        raise ValueError("No valid metric columns found.")

    plot_df = results_df[["Model", "Model Type"] + selected_cols].copy()

    for col in selected_cols:
        plot_df[col] = pd.to_numeric(plot_df[col], errors="coerce")

    plot_df = plot_df.dropna(subset=selected_cols).reset_index(drop=True)

    if plot_df.empty:
        raise ValueError("No valid rows available after removing missing values.")

    # -----------------------------
    # 2. Log-transform very skewed cost columns
    # -----------------------------
    skewed_cols = [
        "Training Time (s)",
        "Inference Time (s)",
        "Inference Time / Doc (ms)",
        "Model Size (MB)",
        "Peak Memory (MB)",
        "Number of Parameters",
    ]

    for col in skewed_cols:
        if col in plot_df.columns:
            plot_df[col] = np.log1p(plot_df[col])

    # -----------------------------
    # 3. Normalize all criteria
    # -----------------------------
    normalized_df = pd.DataFrame()
    normalized_df["Model"] = plot_df["Model"]
    normalized_df["Model Type"] = plot_df["Model Type"]

    for col in predictive_cols:
        normalized_df[col] = normalize_higher_is_better(plot_df[col])

    for col in operational_cost_cols:
        normalized_df[col] = normalize_lower_is_better(plot_df[col])

    for col in rank_cost_cols:
        normalized_df[col] = normalize_lower_is_better(plot_df[col])

    # Clean labels for the figure
    rename_map = {
        "Accuracy": "Accuracy",
        "Macro F1": "Macro F1",
        "Weighted F1": "Weighted F1",
        "Training Time (s)": "Train Time",
        "Inference Time (s)": "Infer Time",
        "Inference Time / Doc (ms)": "Latency",
        "Model Size (MB)": "Size",
        "Peak Memory (MB)": "Memory",
        "Number of Parameters": "Params",
        "Cost Rank": "Cost",
        "Lightweightness Rank": "Lightweight",
        "Deployability Rank": "Deployable",
    }

    normalized_df = normalized_df.rename(columns=rename_map)

    metric_cols = [
        rename_map.get(c, c)
        for c in selected_cols
        if rename_map.get(c, c) in normalized_df.columns
    ]

    # -----------------------------
    # 4. Plot parallel coordinates
    # -----------------------------
    x = np.arange(len(metric_cols))

    plt.figure(figsize=(13, 6))

    model_types = normalized_df["Model Type"].unique()

    color_map = {
        model_type: plt.cm.tab10(i % 10)
        for i, model_type in enumerate(model_types)
    }

    for _, row in normalized_df.iterrows():
        y = row[metric_cols].values.astype(float)

        plt.plot(
            x,
            y,
            marker="o",
            linewidth=1.8,
            alpha=0.75,
            color=color_map[row["Model Type"]],
            label=row["Model Type"],
        )

        # Add model name at the end of the line
        plt.text(
            x[-1] + 0.08,
            y[-1],
            row["Model"],
            fontsize=8,
            va="center",
        )

    # Avoid duplicate legend entries
    handles, labels = plt.gca().get_legend_handles_labels()
    unique = dict(zip(labels, handles))

    plt.legend(
        unique.values(),
        unique.keys(),
        title="Model Family",
        fontsize=8,
        title_fontsize=9,
        loc="lower left",
        bbox_to_anchor=(0, 1.02),
        ncol=2,
        frameon=True,
    )

    plt.xticks(x, metric_cols, rotation=35, ha="right")
    plt.yticks(np.linspace(0, 1, 6))
    plt.ylim(-0.05, 1.05)

    plt.ylabel("Normalized score, higher is better")
    plt.title("Parallel Coordinates Model Profiles")

    plt.grid(True, linestyle="--", linewidth=0.5, alpha=0.6)

    plt.tight_layout()

    output_path = figure_dir / "parallel_coordinates_model_profiles.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Saved parallel coordinates plot to: {output_path}")

    # Save normalized data for inspection
    normalized_output_path = figure_dir / "parallel_coordinates_normalized_values.csv"
    normalized_df.to_csv(normalized_output_path, index=False)
    print(f"Saved normalized values to: {normalized_output_path}")


def main():
    BASE_DIR = Path(r"C:\PythonProjects\ArabicTextClassification")

    results_path = BASE_DIR / "classification_results_summary.csv"
    figure_dir = BASE_DIR / "figures" / "002VisualizationB"

    if not results_path.exists():
        raise FileNotFoundError(
            f"Results file not found:\n{results_path}\n\n"
            "Make sure classification_results_summary.csv is in the same folder as your Python script."
        )

    results_df = pd.read_csv(results_path)

    plot_parallel_coordinates_model_profiles(results_df, figure_dir)


if __name__ == "__main__":
    main()