"""Plot individual model and multi-model ensemble total runoff hysteresis trajectories."""

import os 
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DATA_DIR = os.getenv("DATA_DIR", "./data/runoff")
FIG_DIR = os.getenv("FIG_DIR", "./figures/runoff")
os.makedirs(FIG_DIR, exist_ok=True)

MODELS = ["CanESM5", "CNRM-ESM2-1", "GFDL-ESM4", "NorESM2-LM"]
N_YEARS = 140


def compute_shared_ylim(
    arrays: list[np.ndarray], pad: float = 0.05, lower_bound: float = 0.0
) -> tuple[float, float]:
    """Computes rounded y-axis bounds across arrays while enforcing a physical lower bound."""
    vals = np.concatenate([arr.flatten() for arr in arrays])
    y_min = max(lower_bound, np.floor(np.nanmin(vals) * 10) / 10 - pad)
    y_max = np.ceil(np.nanmax(vals) * 10) / 10 + pad
    return y_min, y_max


def plot_individual_hysteresis(
    models: list[str],
    co2_up: np.ndarray,
    co2_down: np.ndarray,
    df_up_sm: pd.DataFrame,
    df_down_sm: pd.DataFrame,
    ylim: tuple[float, float],
) -> None:
    """Plots 2x2 grid of 10-year smoothed total runoff vs. CO2 concentration."""
    fig, axes = plt.subplots(2, 2, figsize=(15, 11), dpi=150)
    peak_co2 = co2_up[-1]

    for ax, model in zip(axes.flatten(), models):
        ax.plot(co2_up, df_up_sm[model], color="firebrick", lw=2.4, label="Ramp-Up (1% CO2 yr⁻¹)")
        ax.plot(co2_down, df_down_sm[model], color="royalblue", lw=2.4, label="Ramp-Down (1% CDR yr⁻¹)")

        ax.scatter(co2_up[0], df_up_sm[model].iloc[0], color="black", s=55, zorder=5, label="Pre-Industrial Start (~285 ppm)")
        ax.scatter(peak_co2, df_up_sm[model].iloc[-1], color="purple", s=55, zorder=5, label="Peak Warming (~1145 ppm)")
        ax.scatter(co2_down[-1], df_down_sm[model].iloc[-1], color="teal", s=55, zorder=5, label="Restored CDR (~285 ppm)")

        ax.set_ylim(*ylim)
        ax.set_title(f"{model} — Total Runoff vs. CO2 Hysteresis", fontsize=11, fontweight="bold", pad=8)
        ax.set_xlabel("Atmospheric CO2 Concentration [ppm]", fontsize=10, fontweight="bold")
        ax.set_ylabel("Annual Median Runoff [mm/day]", fontsize=10, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend(loc="best", frameon=True, fontsize=8.5)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "mrro_models_co2_hysteresis.png"), dpi=300)
    plt.close(fig)


def plot_individual_timelines(
    models: list[str],
    df_up: pd.DataFrame,
    df_down: pd.DataFrame,
    df_up_sm: pd.DataFrame,
    df_down_sm: pd.DataFrame,
    ylim: tuple[float, float],
) -> None:
    """Plots 2x2 grid of 280-year sequential raw and smoothed runoff trajectories."""
    fig, axes = plt.subplots(2, 2, figsize=(15, 11), dpi=150)
    t_up = np.arange(1, N_YEARS + 1)
    t_down = np.arange(N_YEARS + 1, 2 * N_YEARS + 1)

    for ax, model in zip(axes.flatten(), models):
        ax.plot(t_up, df_up[model].values, color="firebrick", alpha=0.25, lw=1.0, label="Ramp-Up Annual (Raw)")
        ax.plot(t_down, df_down[model].values, color="royalblue", alpha=0.25, lw=1.0, label="Ramp-Down Annual (Raw)")
        ax.plot(t_up, df_up_sm[model].values, color="firebrick", lw=2.4, label="Ramp-Up (10-yr Median)")
        ax.plot(t_down, df_down_sm[model].values, color="royalblue", lw=2.4, label="Ramp-Down (10-yr Median)")
        ax.axvline(x=N_YEARS, color="purple", linestyle="--", lw=1.8, label="CDR Turnaround (Year 140, 4×CO2)")

        ax.set_ylim(*ylim)
        ax.set_title(f"{model} — 280-Year Sequential Runoff Evolution", fontsize=11, fontweight="bold", pad=8)
        ax.set_xlabel("Simulation Year [1–140: 1% CO2 | 141–280: 1% CDR]", fontsize=10, fontweight="bold")
        ax.set_ylabel("Annual Median Runoff [mm/day]", fontsize=10, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend(loc="best", frameon=True, fontsize=8.5)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "mrro_models_280yr_timeline.png"), dpi=300)
    plt.close(fig)


def plot_ensemble_figures(
    models: list[str],
    co2_up: np.ndarray,
    co2_down: np.ndarray,
    df_up_sm: pd.DataFrame,
    df_down_sm: pd.DataFrame,
    ens_up_med: np.ndarray,
    ens_up_q25: np.ndarray,
    ens_up_q75: np.ndarray,
    ens_down_med: np.ndarray,
    ens_down_q25: np.ndarray,
    ens_down_q75: np.ndarray,
    ylim: tuple[float, float],
) -> None:
    """Plots multi-model ensemble median and IQR vs. CO2 and across the 280-year timeline."""
    peak_co2 = co2_up[-1]
    t_up = np.arange(1, N_YEARS + 1)
    t_down = np.arange(N_YEARS, 2 * N_YEARS + 1)
    t_full = np.arange(1, 2 * N_YEARS + 1)

    # 1. Ensemble CO2 Buffer
    fig, ax = plt.subplots(figsize=(10.5, 6.5), dpi=150)
    for model in models:
        ax.plot(co2_up, df_up_sm[model], color="firebrick", alpha=0.20, lw=1.2)
        ax.plot(co2_down, df_down_sm[model], color="royalblue", alpha=0.20, lw=1.2)

    ax.plot(co2_up, ens_up_med, color="firebrick", lw=2.8, label="Ensemble Median: Ramp-Up (1% CO2 yr⁻¹)")
    ax.fill_between(co2_up, ens_up_q25, ens_up_q75, color="firebrick", alpha=0.20, label="Ensemble Spread (Q25–Q75 Up)")
    ax.plot(co2_down, ens_down_med[1:], color="royalblue", lw=2.8, label="Ensemble Median: Ramp-Down (1% CDR yr⁻¹)")
    ax.fill_between(co2_down, ens_down_q25[1:], ens_down_q75[1:], color="royalblue", alpha=0.20, label="Ensemble Spread (Q25–Q75 Down)")

    ax.scatter(co2_up[0], ens_up_med[0], color="black", s=65, zorder=6, label="Pre-Industrial Start (~285 ppm)")
    ax.scatter(peak_co2, ens_up_med[-1], color="purple", s=65, zorder=6, label="Peak Warming Turnaround (~1145 ppm)")
    ax.scatter(co2_down[-1], ens_down_med[-1], color="teal", s=65, zorder=6, label="Restored CDR State (~285 ppm)")

    ax.set_ylim(*ylim)
    ax.set_title("European Total Runoff Reversibility: Ensemble Buffer vs. CO2", fontsize=13, fontweight="bold", pad=10)
    ax.set_xlabel("Atmospheric CO2 Concentration [ppm]", fontsize=11, fontweight="bold")
    ax.set_ylabel("European Median Runoff [mm/day]", fontsize=11, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.55)
    ax.legend(loc="best", frameon=True, fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "mrro_ensemble_co2_hysteresis.png"), dpi=300)
    plt.close(fig)

    # 2. Ensemble 280-Year Timeline
    fig, ax = plt.subplots(figsize=(13, 6.5), dpi=150)
    for model in models:
        m_seq = np.concatenate([df_up_sm[model].values, df_down_sm[model].values])
        ax.plot(t_full, m_seq, color="gray", alpha=0.25, lw=1.1)
    ax.plot([], [], color="gray", alpha=0.5, lw=1.1, label="Individual Models (10-yr Rolling Median)")

    ax.plot(t_up, ens_up_med, color="firebrick", lw=2.6, label="Ensemble Median: Ramp-Up (1% CO2 yr⁻¹)")
    ax.fill_between(t_up, ens_up_q25, ens_up_q75, color="firebrick", alpha=0.20, edgecolor="none", label="Ensemble Spread (Q25–Q75 Up)")
    ax.plot(t_down, ens_down_med, color="royalblue", lw=2.6, label="Ensemble Median: Ramp-Down (1% CDR yr⁻¹)")
    ax.fill_between(t_down, ens_down_q25, ens_down_q75, color="royalblue", alpha=0.20, edgecolor="none", label="Ensemble Spread (Q25–Q75 Down)")
    ax.axvline(x=N_YEARS, color="purple", linestyle="--", lw=1.8, label="CDR Peak Turnaround (Year 140, 4×CO2)")

    ax.set_xlim(1, 2 * N_YEARS)
    ax.set_ylim(*ylim)
    ax.set_title("European Total Runoff Reversibility: 280-Year Sequential Ensemble Timeline", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Simulation Year (Years 1–140: 1% CO2 Ramp-Up | Years 141–280: 1% CDR Ramp-Down)", fontsize=11, fontweight="bold")
    ax.set_ylabel("European Median Runoff [mm/day]", fontsize=11, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.55)
    ax.legend(loc="best", frameon=True, fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "mrro_ensemble_280yr_timeline.png"), dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    df_up = pd.read_csv(os.path.join(DATA_DIR, "ensemble_mrro_up_140yr.csv"))
    df_down = pd.read_csv(os.path.join(DATA_DIR, "ensemble_mrro_down_140yr.csv"))

    common_models = [m for m in MODELS if m in df_up.columns and m in df_down.columns]
    df_up = df_up[common_models].iloc[:N_YEARS]
    df_down = df_down[common_models].iloc[:N_YEARS]

    df_up_sm = df_up.rolling(window=10, min_periods=1).median()
    df_down_sm = df_down.rolling(window=10, min_periods=1).median()

    co2_up = 284.7 * (1.01 ** np.arange(N_YEARS))
    co2_down = co2_up[-1] * (0.99 ** np.arange(N_YEARS))

    ens_up_med = df_up_sm.median(axis=1).values
    ens_up_q25 = df_up_sm.quantile(0.25, axis=1).values
    ens_up_q75 = df_up_sm.quantile(0.75, axis=1).values

    ens_down_med = np.concatenate([[ens_up_med[-1]], df_down_sm.median(axis=1).values])
    ens_down_q25 = np.concatenate([[ens_up_q25[-1]], df_down_sm.quantile(0.25, axis=1).values])
    ens_down_q75 = np.concatenate([[ens_up_q75[-1]], df_down_sm.quantile(0.75, axis=1).values])

    ylim_sm = compute_shared_ylim([df_up_sm.values, df_down_sm.values, ens_up_med, ens_down_med])
    ylim_seq = compute_shared_ylim([df_up.values, df_down.values])

    plot_individual_hysteresis(common_models, co2_up, co2_down, df_up_sm, df_down_sm, ylim_sm)
    plot_individual_timelines(common_models, df_up, df_down, df_up_sm, df_down_sm, ylim_seq)
    plot_ensemble_figures(
        common_models, co2_up, co2_down, df_up_sm, df_down_sm,
        ens_up_med, ens_up_q25, ens_up_q75,
        ens_down_med, ens_down_q25, ens_down_q75, ylim_sm,
    )
    print(f"All 4 total runoff trajectory figures saved to {FIG_DIR}.")
