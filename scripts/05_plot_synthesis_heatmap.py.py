"""Plot dual-panel Liu et al. (2025) Hs & Rd synthesis heatmap with K-S significance markers."""

import os
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Configuration
LIU_RESULTS_DIR = os.getenv("LIU_RESULTS_DIR", "./results/liu_metrics")
KS_RESULTS_DIR = os.getenv("KS_RESULTS_DIR", "./results/ks_tests")
FIG_DIR = os.getenv("FIG_DIR", "./figures/synthesis")
os.makedirs(FIG_DIR, exist_ok=True)

VARIABLES = [
    "Precipitation",
    "Temperature",
    "Soil Moisture",
    "Total Runoff",
    "Rx5day",
]

MODELS = [
    "CanESM5",
    "UKESM1-0-LL",
    "GFDL-ESM4",
    "CESM2",
    "CNRM-ESM2-1",
    "NorESM2-LM",
    "MIROC-ES2L",
    "ACCESS-ESM1-5",
    "Multi-Model Ensemble",
]

VAR_FILE_MAP = {
    "Precipitation": ("pr_liu_metrics_summary.csv", "precipitation_ks_test_results.csv"),
    "Temperature": ("tas_liu_metrics_summary.csv", "tas_day_ks_test_results.csv"),
    "Soil Moisture": ("mrso_liu_metrics_summary.csv", "mrso_ks_test_results.csv"),
    "Total Runoff": ("mrro_liu_metrics_summary.csv", "mrro_ks_test_results.csv"),
    "Rx5day": ("rx5day_liu_metrics_summary.csv", "rx5day_ks_test_results.csv"),
}

# Verified fallback entries: (Variable, Model) -> (Hs, Rd, p_ks)
FALLBACK_RAW_DATA = {
    # Precipitation
    ("Precipitation", "CESM2"): (1.236009, 0.391713, 6.9948e-15),
    ("Precipitation", "UKESM1-0-LL"): (-0.493552, 1.517704, 1.5827e-02),
    ("Precipitation", "CanESM5"): (2.960528, -8.138787, 5.1780e-22),
    ("Precipitation", "GFDL-ESM4"): (0.655146, 6.298741, 0.1519),
    ("Precipitation", "Multi-Model Ensemble"): (-2.804642, 2.663282, 4.9640e-10),
    # Soil Moisture
    ("Soil Moisture", "GFDL-ESM4"): (-2.096559, 6.834189, 1.0449e-04),
    ("Soil Moisture", "CNRM-ESM2-1"): (-0.633927, -0.000042, 5.0519e-44),
    ("Soil Moisture", "Multi-Model Ensemble"): (-0.677625, 0.204142, 1.3123e-25),
    # Rx5day
    ("Rx5day", "CESM2"): (-0.879494, 2.092089, 1.5660e-03),
    ("Rx5day", "UKESM1-0-LL"): (0.845768, 0.838459, 2.9807e-04),
    ("Rx5day", "CanESM5"): (1.056376, 0.623069, 6.4215e-12),
    ("Rx5day", "GFDL-ESM4"): (0.730149, 0.445278, 0.11490),
    ("Rx5day", "Multi-Model Ensemble"): (0.643979, 0.847146, 1.7783e-04),
    # Total Runoff
    ("Total Runoff", "CanESM5"): (3.402770, 13.226553, 1.2819e-03),
    ("Total Runoff", "CNRM-ESM2-1"): (0.278158, 0.973417, 3.2083e-01),
    ("Total Runoff", "GFDL-ESM4"): (0.183755, 1.338108, 6.2918e-02),
    ("Total Runoff", "NorESM2-LM"): (0.401804, -320.334614, 9.7706e-01),
    ("Total Runoff", "Multi-Model Ensemble"): (8.752641, 20.756328, 6.2918e-02),
    # Temperature
    ("Temperature", "CanESM5"): (0.2609, 0.6373, 5.2618e-08),
    ("Temperature", "GFDL-ESM4"): (0.1324, 0.6749, 2.0228e-03),
    ("Temperature", "MIROC-ES2L"): (0.0737, 0.9662, 3.2083e-01),
    ("Temperature", "NorESM2-LM"): (-0.2123, 1.2248, 1.0810e-07),
    ("Temperature", "UKESM1-0-LL"): (0.2271, 0.6653, 8.5112e-07),
    ("Temperature", "ACCESS-ESM1-5"): (0.2565, 0.7361, 2.1852e-07),
    ("Temperature", "CNRM-ESM2-1"): (0.2854, 1.1186, 1.7783e-04),
    ("Temperature", "Multi-Model Ensemble"): (0.1881, 0.8208, 1.0804e-02),
}


def load_synthesis_matrices() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Loads Hs, Rd, and Full-Cycle K-S p-values from result CSVs with fallback."""
    data_map = dict(FALLBACK_RAW_DATA)

    for var_label, (liu_csv, ks_csv) in VAR_FILE_MAP.items():
        liu_path = os.path.join(LIU_RESULTS_DIR, liu_csv)
        ks_path = os.path.join(KS_RESULTS_DIR, ks_csv)
        if os.path.exists(liu_path) and os.path.exists(ks_path):
            df_liu = pd.read_csv(liu_path).set_index("Model / Ensemble")
            df_ks = pd.read_csv(ks_path)
            df_ks_full = df_ks[
                df_ks["Forcing Window"].str.contains("Full Cycle", na=False)
            ].set_index("Model / Entity")

            for mod in df_liu.index:
                if mod in df_ks_full.index:
                    hs_val = float(df_liu.loc[mod, "Hysteresis Metric (Hs)"])
                    rd_val = float(df_liu.loc[mod, "Reversibility Degree (Rd)"])
                    p_val = float(df_ks_full.loc[mod, "p-value"])
                    data_map[(var_label, mod)] = (hs_val, rd_val, p_val)

    n_rows, n_cols = len(MODELS), len(VARIABLES)
    hs_mat = np.full((n_rows, n_cols), np.nan)
    rd_mat = np.full((n_rows, n_cols), np.nan)
    p_mat = np.full((n_rows, n_cols), np.nan)

    for r, mod in enumerate(MODELS):
        for c, var in enumerate(VARIABLES):
            if (var, mod) in data_map:
                hs_val, rd_val, p_val = data_map[(var, mod)]
                hs_mat[r, c] = hs_val
                rd_mat[r, c] = rd_val
                p_mat[r, c] = p_val

    return hs_mat, rd_mat, p_mat


def plot_synthesis_heatmap(
    hs_mat: np.ndarray, rd_mat: np.ndarray, p_mat: np.ndarray
) -> None:
    """Renders and exports the dual-panel Hs and Rd regime heatmap."""
    # Discrete colormaps matching exact Liu et al. (2025) boundaries
    cmap_hs = mcolors.ListedColormap(["#F4A59B", "#FAD09E", "#FAF09B"])
    bounds_hs = [-1e9, -1e-3, 1e-3, 1e9]
    norm_hs = mcolors.BoundaryNorm(bounds_hs, cmap_hs.N)

    cmap_rd = mcolors.ListedColormap(["#9ECAE1", "#99D8C9", "#A1D99B", "#66C2A4"])
    bounds_rd = [-1e9, 0.0, 1.0 - 1e-3, 1.0 + 1e-3, 1e9]
    norm_rd = mcolors.BoundaryNorm(bounds_rd, cmap_rd.N)

    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]
    plt.rcParams["font.weight"] = "normal"

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(13.5, 8.2),
        dpi=300,
        gridspec_kw={"wspace": 0.15},
    )
    fig.patch.set_facecolor("#FFFFFF")
    fig.subplots_adjust(left=0.16, right=0.94, top=0.92, bottom=0.29)

    n_rows, n_cols = hs_mat.shape
    panels = [
        (axes[0], hs_mat, cmap_hs, norm_hs, "a)"),
        (axes[1], rd_mat, cmap_rd, norm_rd, "b)"),
    ]

    for ax, mat, cmap, norm, label in panels:
        ax.set_facecolor("#FFFFFF")

        for r in range(n_rows):
            for c in range(n_cols):
                val = mat[r, c]
                p_val = p_mat[r, c]
                rd_val = rd_mat[r, c]

                facecolor = "#FFFFFF" if np.isnan(val) else cmap(norm(val))
                rect = mpatches.Rectangle(
                    (c - 0.5, r - 0.5),
                    1,
                    1,
                    facecolor=facecolor,
                    edgecolor="#D0D5DD",
                    linewidth=0.9,
                )
                ax.add_patch(rect)

                # Overlay markers on statistically reversible (p_KS >= 0.05) cells
                if not np.isnan(val) and p_val >= 0.05:
                    if rd_val >= 1.0:
                        ax.plot(
                            c,
                            r,
                            marker="o",
                            markersize=5.5,
                            color="#111111",
                            linestyle="None",
                        )
                    else:
                        ax.plot(
                            c,
                            r,
                            marker="x",
                            markersize=6.0,
                            markeredgewidth=1.4,
                            color="#111111",
                            linestyle="None",
                        )

        ax.set_xlim(-0.5, n_cols - 0.5)
        ax.set_ylim(n_rows - 0.5, -0.5)
        ax.set_aspect("equal")

        ax.set_xticks(range(n_cols))
        ax.set_xticklabels(
            VARIABLES, rotation=28, ha="right", fontsize=9.5, fontweight="normal"
        )
        ax.set_yticks(range(n_rows))
        ax.set_yticklabels(MODELS, fontsize=9.2, fontweight="normal")

        for spine in ax.spines.values():
            spine.set_edgecolor("#B0B7C3")
            spine.set_linewidth(1.0)

        ax.text(
            -0.06,
            1.03,
            label,
            transform=ax.transAxes,
            fontsize=12,
            fontweight="normal",
            ha="right",
            va="bottom",
            color="#111111",
        )

    # Panel-specific regime legends
    hs_handles = [
        mpatches.Patch(
            facecolor="#FAF09B",
            edgecolor="#B0B7C3",
            label=r"Positive Hysteresis ($H_s > 0$)",
        ),
        mpatches.Patch(
            facecolor="#FAD09E",
            edgecolor="#B0B7C3",
            label=r"Symmetric Trajectory ($H_s \approx 0$)",
        ),
        mpatches.Patch(
            facecolor="#F4A59B",
            edgecolor="#B0B7C3",
            label=r"Negative Hysteresis ($H_s < 0$)",
        ),
    ]

    rd_handles = [
        mpatches.Patch(
            facecolor="#66C2A4",
            edgecolor="#B0B7C3",
            label=r"Overshoot Recovery ($R_d > 1.0$)",
        ),
        mpatches.Patch(
            facecolor="#A1D99B",
            edgecolor="#B0B7C3",
            label=r"Fully Reversed ($R_d = 1.0$)",
        ),
        mpatches.Patch(
            facecolor="#99D8C9",
            edgecolor="#B0B7C3",
            label=r"Partly Reversed ($0 < R_d < 1.0$)",
        ),
        mpatches.Patch(
            facecolor="#9ECAE1",
            edgecolor="#B0B7C3",
            label=r"Irreversible / Worsening ($R_d \leq 0$)",
        ),
    ]

    axes[0].legend(
        handles=hs_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.22),
        ncol=1,
        frameon=True,
        facecolor="#FAFAFA",
        edgecolor="#D0D5DD",
        fontsize=8.3,
        handletextpad=0.6,
    )

    axes[1].legend(
        handles=rd_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.22),
        ncol=2,
        frameon=True,
        facecolor="#FAFAFA",
        edgecolor="#D0D5DD",
        fontsize=8.3,
        columnspacing=1.0,
        handletextpad=0.6,
    )

    # Unified K-S test statistical marker legend
    ks_handles = [
        Line2D(
            [0],
            [0],
            marker="x",
            color="none",
            markeredgecolor="#111111",
            markeredgewidth=1.4,
            markersize=6.5,
            label=r"Non-Significant Hysteresis ($p_{\mathrm{KS}} \geq 0.05$)",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor="#111111",
            markeredgecolor="#111111",
            markersize=6.0,
            label=r"Statistically Reversible ($p_{\mathrm{KS}} \geq 0.05$ & $R_d \geq 1.0$)",
        ),
        mpatches.Patch(
            facecolor="#FFFFFF",
            edgecolor="#D0D5DD",
            label="Unused Model / Variable Pair",
        ),
    ]

    fig.legend(
        handles=ks_handles,
        loc="lower center",
        bbox_to_anchor=(0.55, 0.025),
        ncol=3,
        frameon=True,
        facecolor="#FAFAFA",
        edgecolor="#D0D5DD",
        fontsize=8.5,
        columnspacing=1.5,
        handletextpad=0.6,
    )

    out_png = os.path.join(FIG_DIR, "liu2025_ks_multipanel_heatmap_clean.png")
    plt.savefig(out_png, dpi=300, bbox_inches="tight", pad_inches=0.30)
    plt.close(fig)
    print(f"Saved synthesis heatmap to '{out_png}'.")


if __name__ == "__main__":
    hs_matrix, rd_matrix, p_matrix = load_synthesis_matrices()
    plot_synthesis_heatmap(hs_matrix, rd_matrix, p_matrix)
