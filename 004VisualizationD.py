
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# Model label mapping
# ============================================================

model_label_map = {
    "SVM_RBF_TFIDF": "RBF-SVM",
    "Linear_SVM_TFIDF": "Linear SVM",
    "Logistic_Regression_TFIDF": "Logistic Regression",
    "Naive_Bayes_TFIDF": "Naive Bayes",
    "DNN": "DNN",
    "CNN-LSTM": "CNN-LSTM",
    "Pretrained_Embeddings_LogReg": "MiniLM Encoder",
    "AraBERT_FineTuned": "AraBERT",
    "GPT2_Medium_FineTuned": "GPT-2 Medium",
}


# ============================================================
# Normalization Helpers
# ============================================================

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


def classify_level(score):
    if score >= 0.75:
        return "High"
    elif score >= 0.45:
        return "Medium"
    else:
        return "Low"


# ============================================================
# Pareto Frontier Logic
# ============================================================

def find_pareto_status(df, performance_col, cost_col):
    """
    Pareto logic.

    performance_col:
        Higher is better.

    cost_col:
        Lower is better.

    A model is dominated if another model has:
        performance >= current performance
        cost <= current cost
    and at least one of them is strictly better.
    """

    pareto_flags = []
    dominated_by_list = []

    for i, row_i in df.iterrows():
        perf_i = row_i[performance_col]
        cost_i = row_i[cost_col]

        dominated = False
        dominators = []

        for j, row_j in df.iterrows():
            if i == j:
                continue

            perf_j = row_j[performance_col]
            cost_j = row_j[cost_col]

            better_or_equal_perf = perf_j >= perf_i
            lower_or_equal_cost = cost_j <= cost_i
            strictly_better = (perf_j > perf_i) or (cost_j < cost_i)

            if better_or_equal_perf and lower_or_equal_cost and strictly_better:
                dominated = True
                dominators.append(row_j["Model"])

        pareto_flags.append(not dominated)

        if dominated:
            dominated_by_list.append("; ".join(dominators))
        else:
            dominated_by_list.append("None")

    return pareto_flags, dominated_by_list


# ============================================================
# Option D: Pareto Frontier Plot
# ============================================================

def plot_pareto_frontier_macro_f1_vs_latency(results_df, figure_dir):
    """
    Creates a Pareto frontier plot using:

    x-axis:
        Inference Time / Doc (ms), lower is better

    y-axis:
        Macro F1, higher is better

    Bubble size:
        Model Size (MB)

    Color:
        Model Type
    """

    figure_dir = Path(figure_dir)
    figure_dir.mkdir(parents=True, exist_ok=True)

    required_cols = [
        "Model",
        "Model Type",
        "Macro F1",
        "Inference Time / Doc (ms)",
        "Model Size (MB)",
    ]

    missing_cols = [c for c in required_cols if c not in results_df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns for Pareto plot: {missing_cols}")

    plot_df = results_df[required_cols].copy()

    numeric_cols = [
        "Macro F1",
        "Inference Time / Doc (ms)",
        "Model Size (MB)",
    ]

    for col in numeric_cols:
        plot_df[col] = pd.to_numeric(plot_df[col], errors="coerce")

    plot_df = plot_df.dropna(subset=numeric_cols).reset_index(drop=True)

    pareto_flags, dominated_by = find_pareto_status(
        plot_df,
        performance_col="Macro F1",
        cost_col="Inference Time / Doc (ms)",
    )

    plot_df["Pareto Efficient"] = pareto_flags
    plot_df["Dominated By"] = dominated_by

    # Bubble size based on model size
    model_size = plot_df["Model Size (MB)"]

    if model_size.max() == model_size.min():
        bubble_sizes = pd.Series(np.full(len(plot_df), 350), index=plot_df.index)
    else:
        bubble_sizes = 120 + (
            (model_size - model_size.min()) /
            (model_size.max() - model_size.min())
        ) * 900

    model_types = plot_df["Model Type"].unique()

    color_map = {
        model_type: plt.cm.tab10(i % 10)
        for i, model_type in enumerate(model_types)
    }

    plt.figure(figsize=(10, 6.5))

    # Plot all model points
    for model_type in model_types:
        subset = plot_df[plot_df["Model Type"] == model_type]
        subset_sizes = bubble_sizes.loc[subset.index]

        plt.scatter(
            subset["Inference Time / Doc (ms)"],
            subset["Macro F1"],
            s=subset_sizes,
            alpha=0.60,
            edgecolors="black",
            linewidth=0.8,
            color=color_map[model_type],
            label=model_type,
        )

    # Highlight Pareto-efficient models
    pareto_df = plot_df[plot_df["Pareto Efficient"]].copy()
    pareto_df = pareto_df.sort_values(
        by="Inference Time / Doc (ms)",
        ascending=True,
    )

    plt.scatter(
        pareto_df["Inference Time / Doc (ms)"],
        pareto_df["Macro F1"],
        s=bubble_sizes.loc[pareto_df.index] + 180,
        facecolors="none",
        edgecolors="black",
        linewidth=2.2,
        label="Pareto-efficient",
    )

    # Draw frontier line
    plt.plot(
        pareto_df["Inference Time / Doc (ms)"],
        pareto_df["Macro F1"],
        linestyle="--",
        linewidth=1.5,
        color="black",
        alpha=0.8,
    )

    # Annotate model names
    for _, row in plot_df.iterrows():
        label = model_label_map.get(row["Model"], row["Model"])

        if row["Pareto Efficient"]:
            label = label + " *"

        plt.annotate(
            label,
            (row["Inference Time / Doc (ms)"], row["Macro F1"]),
            textcoords="offset points",
            xytext=(6, 5),
            ha="left",
            fontsize=8,
        )

    plt.xscale("log")

    plt.xlabel("Inference Time per Document (ms), lower is better")
    plt.ylabel("Macro-F1, higher is better")
    plt.title("Pareto Frontier: Predictive Quality vs Inference Cost")

    plt.grid(True, linestyle="--", linewidth=0.5, alpha=0.6)

    handles, labels = plt.gca().get_legend_handles_labels()
    unique = dict(zip(labels, handles))

    plt.legend(
        unique.values(),
        unique.keys(),
        fontsize=8,
        title="Model Family",
        title_fontsize=9,
        loc="best",
    )

    plt.tight_layout()

    output_path = figure_dir / "pareto_frontier_macro_f1_vs_latency.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Saved Pareto frontier plot to: {output_path}")

    pareto_status_path = figure_dir / "pareto_frontier_status.csv"
    plot_df.to_csv(pareto_status_path, index=False)

    print(f"Saved Pareto status table to: {pareto_status_path}")

    return plot_df[["Model", "Pareto Efficient", "Dominated By"]]


# ============================================================
# Option E: Pareto-Aware Scorecard
# ============================================================

def build_pareto_aware_model_selection_scorecard(results_df, pareto_status_df, output_dir):
    """
    Builds a Pareto-aware model-selection scorecard.

    The scorecard includes:
    - Predictive Quality
    - Efficiency
    - Lightweightness
    - Deployability
    - Pareto Efficient?
    - Dominated By
    - Balanced Score
    - Suggested Practical Role
    """

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    required_cols = [
        "Model",
        "Model Type",
        "Accuracy",
        "Macro F1",
        "Weighted F1",
        "Training Time (s)",
        "Inference Time (s)",
        "Inference Time / Doc (ms)",
        "Model Size (MB)",
        "Peak Memory (MB)",
        "Number of Parameters",
    ]

    missing_cols = [c for c in required_cols if c not in results_df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns for scorecard: {missing_cols}")

    df = results_df[required_cols].copy()

    numeric_cols = [
        "Accuracy",
        "Macro F1",
        "Weighted F1",
        "Training Time (s)",
        "Inference Time (s)",
        "Inference Time / Doc (ms)",
        "Model Size (MB)",
        "Peak Memory (MB)",
        "Number of Parameters",
    ]

    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=numeric_cols).reset_index(drop=True)

    # Merge Pareto status
    df = df.merge(pareto_status_df, on="Model", how="left")

    df["Pareto Efficient"] = df["Pareto Efficient"].fillna(False)
    df["Dominated By"] = df["Dominated By"].fillna("Not evaluated")

    # Copy for normalized scoring
    df_norm = df.copy()

    # Log-transform skewed operational metrics before normalization
    skewed_cols = [
        "Training Time (s)",
        "Inference Time (s)",
        "Inference Time / Doc (ms)",
        "Model Size (MB)",
        "Peak Memory (MB)",
        "Number of Parameters",
    ]

    for col in skewed_cols:
        df_norm[col] = np.log1p(df_norm[col])

    # -----------------------------
    # Group scores
    # -----------------------------

    df_norm["Predictive Quality Score"] = (
        normalize_higher_is_better(df_norm["Accuracy"])
        + normalize_higher_is_better(df_norm["Macro F1"])
        + normalize_higher_is_better(df_norm["Weighted F1"])
    ) / 3.0

    df_norm["Efficiency Score"] = (
        normalize_lower_is_better(df_norm["Training Time (s)"])
        + normalize_lower_is_better(df_norm["Inference Time (s)"])
        + normalize_lower_is_better(df_norm["Inference Time / Doc (ms)"])
    ) / 3.0

    df_norm["Lightweightness Score"] = (
        normalize_lower_is_better(df_norm["Model Size (MB)"])
        + normalize_lower_is_better(df_norm["Peak Memory (MB)"])
        + normalize_lower_is_better(df_norm["Number of Parameters"])
    ) / 3.0

    df_norm["Deployability Score"] = (
        0.50 * df_norm["Efficiency Score"]
        + 0.50 * df_norm["Lightweightness Score"]
    )

    df_norm["Balanced Score"] = (
        0.40 * df_norm["Predictive Quality Score"]
        + 0.25 * df_norm["Efficiency Score"]
        + 0.20 * df_norm["Lightweightness Score"]
        + 0.15 * df_norm["Deployability Score"]
    )

    # -----------------------------
    # Readable scorecard
    # -----------------------------

    scorecard = pd.DataFrame()

    scorecard["Model"] = df_norm["Model"].map(model_label_map).fillna(df_norm["Model"])
    scorecard["Model Type"] = df_norm["Model Type"]

    scorecard["Predictive Quality"] = df_norm["Predictive Quality Score"].apply(classify_level)
    scorecard["Efficiency"] = df_norm["Efficiency Score"].apply(classify_level)
    scorecard["Lightweightness"] = df_norm["Lightweightness Score"].apply(classify_level)
    scorecard["Deployability"] = df_norm["Deployability Score"].apply(classify_level)

    scorecard["Predictive Quality Score"] = df_norm["Predictive Quality Score"].round(3)
    scorecard["Efficiency Score"] = df_norm["Efficiency Score"].round(3)
    scorecard["Lightweightness Score"] = df_norm["Lightweightness Score"].round(3)
    scorecard["Deployability Score"] = df_norm["Deployability Score"].round(3)
    scorecard["Balanced Score"] = df_norm["Balanced Score"].round(3)

    scorecard["Pareto Efficient"] = df_norm["Pareto Efficient"].map({
        True: "Yes",
        False: "No",
    })

    scorecard["Dominated By"] = df_norm["Dominated By"].apply(
        lambda x: "; ".join(
            model_label_map.get(item.strip(), item.strip())
            for item in str(x).split(";")
        ) if x != "None" and x != "Not evaluated" else x
    )

    # -----------------------------
    # Practical role generation
    # -----------------------------

    best_predictive_idx = df_norm["Predictive Quality Score"].idxmax()
    best_efficiency_idx = df_norm["Efficiency Score"].idxmax()
    best_lightweight_idx = df_norm["Lightweightness Score"].idxmax()
    best_balanced_idx = df_norm["Balanced Score"].idxmax()

    roles = []

    for idx, row in df_norm.iterrows():
        role_parts = []

        if idx == best_predictive_idx:
            role_parts.append("Best accuracy-oriented choice")

        if idx == best_efficiency_idx:
            role_parts.append("Best efficiency-oriented choice")

        if idx == best_lightweight_idx:
            role_parts.append("Best lightweight choice")

        if idx == best_balanced_idx:
            role_parts.append("Best balanced trade-off")

        if row["Pareto Efficient"]:
            role_parts.append("Pareto-efficient under Macro-F1 vs latency")
        else:
            role_parts.append("Dominated under Macro-F1 vs latency")

        if not role_parts:
            role_parts.append("Secondary baseline")

        roles.append("; ".join(role_parts))

    scorecard["Suggested Practical Role"] = roles

    scorecard = scorecard.sort_values(
        by="Balanced Score",
        ascending=False,
    ).reset_index(drop=True)

    # -----------------------------
    # Save outputs
    # -----------------------------

    csv_path = output_dir / "pareto_aware_model_selection_scorecard.csv"
    latex_path = output_dir / "pareto_aware_model_selection_scorecard.tex"

    scorecard.to_csv(csv_path, index=False)

    latex_cols = [
        "Model",
        "Predictive Quality",
        "Efficiency",
        "Lightweightness",
        "Deployability",
        "Pareto Efficient",
        "Balanced Score",
        "Suggested Practical Role",
    ]

    latex_df = scorecard[latex_cols].copy()

    latex_df.to_latex(
        latex_path,
        index=False,
        escape=False,
        float_format="%.3f",
    )

    print(f"Saved Pareto-aware scorecard CSV to: {csv_path}")
    print(f"Saved Pareto-aware scorecard LaTeX table to: {latex_path}")

    print("\nPareto-Aware Model-Selection Scorecard:")
    print(scorecard)

    return scorecard


# ============================================================
# Main
# ============================================================

def main():
    BASE_DIR = Path(r"C:\PythonProjects\ArabicTextClassification")

    results_path = BASE_DIR / "classification_results_summary.csv"
    figure_dir = BASE_DIR / "figures" / "004VisualizationD"

    if not results_path.exists():
        raise FileNotFoundError(
            f"Results file not found:\n{results_path}\n\n"
            "Make sure classification_results_summary.csv is in the same folder as your Python script."
        )

    results_df = pd.read_csv(results_path)

    # Option D: Pareto frontier plot and Pareto status
    pareto_status_df = plot_pareto_frontier_macro_f1_vs_latency(
        results_df,
        figure_dir,
    )

    # Option E: Pareto-aware scorecard
    build_pareto_aware_model_selection_scorecard(
        results_df,
        pareto_status_df,
        figure_dir,
    )


if __name__ == "__main__":
    main()

#########################################################################
# from pathlib import Path
# import numpy as np
# import pandas as pd
# import matplotlib.pyplot as plt
#
#
# # ============================================================
# # Normalization Helpers
# # ============================================================
#
# def normalize_higher_is_better(series):
#     series = pd.to_numeric(series, errors="coerce")
#     min_val = series.min()
#     max_val = series.max()
#
#     if pd.isna(min_val) or pd.isna(max_val):
#         return series
#
#     if max_val == min_val:
#         return pd.Series(1.0, index=series.index)
#
#     return (series - min_val) / (max_val - min_val)
#
#
# def normalize_lower_is_better(series):
#     series = pd.to_numeric(series, errors="coerce")
#     min_val = series.min()
#     max_val = series.max()
#
#     if pd.isna(min_val) or pd.isna(max_val):
#         return series
#
#     if max_val == min_val:
#         return pd.Series(1.0, index=series.index)
#
#     return 1.0 - ((series - min_val) / (max_val - min_val))
#
#
# def classify_level(score):
#     if score >= 0.75:
#         return "High"
#     elif score >= 0.45:
#         return "Medium"
#     else:
#         return "Low"
#
#
# # ============================================================
# # Pareto Frontier Logic
# # ============================================================
#
# def find_pareto_status(df, performance_col, cost_col):
#     """
#     Pareto logic.
#
#     performance_col:
#         Higher is better.
#
#     cost_col:
#         Lower is better.
#
#     A model is dominated if another model has:
#         performance >= current performance
#         cost <= current cost
#     and at least one of them is strictly better.
#     """
#
#     pareto_flags = []
#     dominated_by_list = []
#
#     for i, row_i in df.iterrows():
#         perf_i = row_i[performance_col]
#         cost_i = row_i[cost_col]
#
#         dominated = False
#         dominators = []
#
#         for j, row_j in df.iterrows():
#             if i == j:
#                 continue
#
#             perf_j = row_j[performance_col]
#             cost_j = row_j[cost_col]
#
#             better_or_equal_perf = perf_j >= perf_i
#             lower_or_equal_cost = cost_j <= cost_i
#             strictly_better = (perf_j > perf_i) or (cost_j < cost_i)
#
#             if better_or_equal_perf and lower_or_equal_cost and strictly_better:
#                 dominated = True
#                 dominators.append(row_j["Model"])
#
#         pareto_flags.append(not dominated)
#
#         if dominated:
#             dominated_by_list.append("; ".join(dominators))
#         else:
#             dominated_by_list.append("None")
#
#     return pareto_flags, dominated_by_list
#
#
# # ============================================================
# # Option D: Pareto Frontier Plot
# # ============================================================
#
# def plot_pareto_frontier_macro_f1_vs_latency(results_df, figure_dir):
#     """
#     Creates a Pareto frontier plot using:
#
#     x-axis:
#         Inference Time / Doc (ms), lower is better
#
#     y-axis:
#         Macro F1, higher is better
#
#     Bubble size:
#         Model Size (MB)
#
#     Color:
#         Model Type
#     """
#
#     figure_dir = Path(figure_dir)
#     figure_dir.mkdir(parents=True, exist_ok=True)
#
#     required_cols = [
#         "Model",
#         "Model Type",
#         "Macro F1",
#         "Inference Time / Doc (ms)",
#         "Model Size (MB)",
#     ]
#
#     missing_cols = [c for c in required_cols if c not in results_df.columns]
#     if missing_cols:
#         raise ValueError(f"Missing required columns for Pareto plot: {missing_cols}")
#
#     plot_df = results_df[required_cols].copy()
#
#     numeric_cols = [
#         "Macro F1",
#         "Inference Time / Doc (ms)",
#         "Model Size (MB)",
#     ]
#
#     for col in numeric_cols:
#         plot_df[col] = pd.to_numeric(plot_df[col], errors="coerce")
#
#     plot_df = plot_df.dropna(subset=numeric_cols).reset_index(drop=True)
#
#     pareto_flags, dominated_by = find_pareto_status(
#         plot_df,
#         performance_col="Macro F1",
#         cost_col="Inference Time / Doc (ms)",
#     )
#
#     plot_df["Pareto Efficient"] = pareto_flags
#     plot_df["Dominated By"] = dominated_by
#
#     # Bubble size based on model size
#     model_size = plot_df["Model Size (MB)"]
#
#     if model_size.max() == model_size.min():
#         bubble_sizes = pd.Series(np.full(len(plot_df), 350), index=plot_df.index)
#     else:
#         bubble_sizes = 120 + (
#             (model_size - model_size.min()) /
#             (model_size.max() - model_size.min())
#         ) * 900
#
#     model_types = plot_df["Model Type"].unique()
#
#     color_map = {
#         model_type: plt.cm.tab10(i % 10)
#         for i, model_type in enumerate(model_types)
#     }
#
#     plt.figure(figsize=(10, 6.5))
#
#     # Plot all model points
#     for model_type in model_types:
#         subset = plot_df[plot_df["Model Type"] == model_type]
#         subset_sizes = bubble_sizes.loc[subset.index]
#
#         plt.scatter(
#             subset["Inference Time / Doc (ms)"],
#             subset["Macro F1"],
#             s=subset_sizes,
#             alpha=0.60,
#             edgecolors="black",
#             linewidth=0.8,
#             color=color_map[model_type],
#             label=model_type,
#         )
#
#     # Highlight Pareto-efficient models
#     pareto_df = plot_df[plot_df["Pareto Efficient"]].copy()
#     pareto_df = pareto_df.sort_values(
#         by="Inference Time / Doc (ms)",
#         ascending=True,
#     )
#
#     plt.scatter(
#         pareto_df["Inference Time / Doc (ms)"],
#         pareto_df["Macro F1"],
#         s=bubble_sizes.loc[pareto_df.index] + 180,
#         facecolors="none",
#         edgecolors="black",
#         linewidth=2.2,
#         label="Pareto-efficient",
#     )
#
#     # Draw frontier line
#     plt.plot(
#         pareto_df["Inference Time / Doc (ms)"],
#         pareto_df["Macro F1"],
#         linestyle="--",
#         linewidth=1.5,
#         color="black",
#         alpha=0.8,
#     )
#
#     # Annotate model names
#     for _, row in plot_df.iterrows():
#         label = row["Model"]
#         if row["Pareto Efficient"]:
#             label = label + " *"
#
#         plt.annotate(
#             label,
#             (row["Inference Time / Doc (ms)"], row["Macro F1"]),
#             textcoords="offset points",
#             xytext=(6, 5),
#             ha="left",
#             fontsize=8,
#         )
#
#     plt.xscale("log")
#
#     plt.xlabel("Inference Time per Document (ms), lower is better")
#     plt.ylabel("Macro-F1, higher is better")
#     plt.title("Pareto Frontier: Predictive Quality vs Inference Cost")
#
#     plt.grid(True, linestyle="--", linewidth=0.5, alpha=0.6)
#
#     handles, labels = plt.gca().get_legend_handles_labels()
#     unique = dict(zip(labels, handles))
#
#     plt.legend(
#         unique.values(),
#         unique.keys(),
#         fontsize=8,
#         title="Model Family",
#         title_fontsize=9,
#         loc="best",
#     )
#
#     plt.tight_layout()
#
#     output_path = figure_dir / "pareto_frontier_macro_f1_vs_latency.png"
#     plt.savefig(output_path, dpi=300, bbox_inches="tight")
#     plt.close()
#
#     print(f"Saved Pareto frontier plot to: {output_path}")
#
#     pareto_status_path = figure_dir / "pareto_frontier_status.csv"
#     plot_df.to_csv(pareto_status_path, index=False)
#
#     print(f"Saved Pareto status table to: {pareto_status_path}")
#
#     return plot_df[["Model", "Pareto Efficient", "Dominated By"]]
#
#
# # ============================================================
# # Option E: Pareto-Aware Scorecard
# # ============================================================
#
# def build_pareto_aware_model_selection_scorecard(results_df, pareto_status_df, output_dir):
#     """
#     Builds a Pareto-aware model-selection scorecard.
#
#     The scorecard includes:
#     - Predictive Quality
#     - Efficiency
#     - Lightweightness
#     - Deployability
#     - Pareto Efficient?
#     - Dominated By
#     - Balanced Score
#     - Suggested Practical Role
#     """
#
#     output_dir = Path(output_dir)
#     output_dir.mkdir(parents=True, exist_ok=True)
#
#     required_cols = [
#         "Model",
#         "Model Type",
#         "Accuracy",
#         "Macro F1",
#         "Weighted F1",
#         "Training Time (s)",
#         "Inference Time (s)",
#         "Inference Time / Doc (ms)",
#         "Model Size (MB)",
#         "Peak Memory (MB)",
#         "Number of Parameters",
#     ]
#
#     missing_cols = [c for c in required_cols if c not in results_df.columns]
#     if missing_cols:
#         raise ValueError(f"Missing required columns for scorecard: {missing_cols}")
#
#     df = results_df[required_cols].copy()
#
#     numeric_cols = [
#         "Accuracy",
#         "Macro F1",
#         "Weighted F1",
#         "Training Time (s)",
#         "Inference Time (s)",
#         "Inference Time / Doc (ms)",
#         "Model Size (MB)",
#         "Peak Memory (MB)",
#         "Number of Parameters",
#     ]
#
#     for col in numeric_cols:
#         df[col] = pd.to_numeric(df[col], errors="coerce")
#
#     df = df.dropna(subset=numeric_cols).reset_index(drop=True)
#
#     # Merge Pareto status
#     df = df.merge(pareto_status_df, on="Model", how="left")
#
#     df["Pareto Efficient"] = df["Pareto Efficient"].fillna(False)
#     df["Dominated By"] = df["Dominated By"].fillna("Not evaluated")
#
#     # Copy for normalized scoring
#     df_norm = df.copy()
#
#     # Log-transform skewed operational metrics before normalization
#     skewed_cols = [
#         "Training Time (s)",
#         "Inference Time (s)",
#         "Inference Time / Doc (ms)",
#         "Model Size (MB)",
#         "Peak Memory (MB)",
#         "Number of Parameters",
#     ]
#
#     for col in skewed_cols:
#         df_norm[col] = np.log1p(df_norm[col])
#
#     # -----------------------------
#     # Group scores
#     # -----------------------------
#
#     df_norm["Predictive Quality Score"] = (
#         normalize_higher_is_better(df_norm["Accuracy"])
#         + normalize_higher_is_better(df_norm["Macro F1"])
#         + normalize_higher_is_better(df_norm["Weighted F1"])
#     ) / 3.0
#
#     df_norm["Efficiency Score"] = (
#         normalize_lower_is_better(df_norm["Training Time (s)"])
#         + normalize_lower_is_better(df_norm["Inference Time (s)"])
#         + normalize_lower_is_better(df_norm["Inference Time / Doc (ms)"])
#     ) / 3.0
#
#     df_norm["Lightweightness Score"] = (
#         normalize_lower_is_better(df_norm["Model Size (MB)"])
#         + normalize_lower_is_better(df_norm["Peak Memory (MB)"])
#         + normalize_lower_is_better(df_norm["Number of Parameters"])
#     ) / 3.0
#
#     df_norm["Deployability Score"] = (
#         0.50 * df_norm["Efficiency Score"]
#         + 0.50 * df_norm["Lightweightness Score"]
#     )
#
#     df_norm["Balanced Score"] = (
#         0.40 * df_norm["Predictive Quality Score"]
#         + 0.25 * df_norm["Efficiency Score"]
#         + 0.20 * df_norm["Lightweightness Score"]
#         + 0.15 * df_norm["Deployability Score"]
#     )
#
#     # -----------------------------
#     # Readable scorecard
#     # -----------------------------
#
#     scorecard = pd.DataFrame()
#
#     scorecard["Model"] = df_norm["Model"]
#     scorecard["Model Type"] = df_norm["Model Type"]
#
#     scorecard["Predictive Quality"] = df_norm["Predictive Quality Score"].apply(classify_level)
#     scorecard["Efficiency"] = df_norm["Efficiency Score"].apply(classify_level)
#     scorecard["Lightweightness"] = df_norm["Lightweightness Score"].apply(classify_level)
#     scorecard["Deployability"] = df_norm["Deployability Score"].apply(classify_level)
#
#     scorecard["Predictive Quality Score"] = df_norm["Predictive Quality Score"].round(3)
#     scorecard["Efficiency Score"] = df_norm["Efficiency Score"].round(3)
#     scorecard["Lightweightness Score"] = df_norm["Lightweightness Score"].round(3)
#     scorecard["Deployability Score"] = df_norm["Deployability Score"].round(3)
#     scorecard["Balanced Score"] = df_norm["Balanced Score"].round(3)
#
#     scorecard["Pareto Efficient"] = df_norm["Pareto Efficient"].map({
#         True: "Yes",
#         False: "No",
#     })
#
#     scorecard["Dominated By"] = df_norm["Dominated By"]
#
#     # -----------------------------
#     # Practical role generation
#     # -----------------------------
#
#     best_predictive_idx = df_norm["Predictive Quality Score"].idxmax()
#     best_efficiency_idx = df_norm["Efficiency Score"].idxmax()
#     best_lightweight_idx = df_norm["Lightweightness Score"].idxmax()
#     best_balanced_idx = df_norm["Balanced Score"].idxmax()
#
#     roles = []
#
#     for idx, row in df_norm.iterrows():
#         role_parts = []
#
#         if idx == best_predictive_idx:
#             role_parts.append("Best accuracy-oriented choice")
#
#         if idx == best_efficiency_idx:
#             role_parts.append("Best efficiency-oriented choice")
#
#         if idx == best_lightweight_idx:
#             role_parts.append("Best lightweight choice")
#
#         if idx == best_balanced_idx:
#             role_parts.append("Best balanced trade-off")
#
#         if row["Pareto Efficient"]:
#             role_parts.append("Pareto-efficient under Macro-F1 vs latency")
#         else:
#             role_parts.append("Dominated under Macro-F1 vs latency")
#
#         if not role_parts:
#             role_parts.append("Secondary baseline")
#
#         roles.append("; ".join(role_parts))
#
#     scorecard["Suggested Practical Role"] = roles
#
#     scorecard = scorecard.sort_values(
#         by="Balanced Score",
#         ascending=False,
#     ).reset_index(drop=True)
#
#     # -----------------------------
#     # Save outputs
#     # -----------------------------
#
#     csv_path = output_dir / "pareto_aware_model_selection_scorecard.csv"
#     latex_path = output_dir / "pareto_aware_model_selection_scorecard.tex"
#
#     scorecard.to_csv(csv_path, index=False)
#
#     latex_cols = [
#         "Model",
#         "Predictive Quality",
#         "Efficiency",
#         "Lightweightness",
#         "Deployability",
#         "Pareto Efficient",
#         "Balanced Score",
#         "Suggested Practical Role",
#     ]
#
#     latex_df = scorecard[latex_cols].copy()
#
#     latex_df.to_latex(
#         latex_path,
#         index=False,
#         escape=False,
#         float_format="%.3f",
#     )
#
#     print(f"Saved Pareto-aware scorecard CSV to: {csv_path}")
#     print(f"Saved Pareto-aware scorecard LaTeX table to: {latex_path}")
#
#     print("\nPareto-Aware Model-Selection Scorecard:")
#     print(scorecard)
#
#     return scorecard
#
#
# # ============================================================
# # Main
# # ============================================================
#
# def main():
#     BASE_DIR = Path(r"C:\PythonProjects\ArabicTextClassification")
#
#     results_path = BASE_DIR / "classification_results_summary.csv"
#     figure_dir = BASE_DIR / "figures" / "004VisualizationD"
#
#     if not results_path.exists():
#         raise FileNotFoundError(
#             f"Results file not found:\n{results_path}\n\n"
#             "Make sure classification_results_summary.csv is in the same folder as your Python script."
#         )
#
#     results_df = pd.read_csv(results_path)
#
#     # Option D: Pareto frontier plot and Pareto status
#     pareto_status_df = plot_pareto_frontier_macro_f1_vs_latency(
#         results_df,
#         figure_dir,
#     )
#
#     # Option E: Pareto-aware scorecard
#     build_pareto_aware_model_selection_scorecard(
#         results_df,
#         pareto_status_df,
#         figure_dir,
#     )
#
#
# if __name__ == "__main__":
#     main()