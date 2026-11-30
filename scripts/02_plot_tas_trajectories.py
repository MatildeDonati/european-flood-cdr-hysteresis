"""Plot individual model and multi-model ensemble temperature hysteresis trajectories."""

import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DATA_DIR = os.getenv("DATA_DIR", "./data/temperature")
FIG_DIR = os.getenv("FIG_DIR", "./figures/temperature")
os.makedirs(FIG_DIR, exist_ok=True)

MODELS = [
    "CanESM5",
    "GFDL-ESM4",
    "MIROC-ES2L",
    "NorESM2-LM",
    "UKESM1-0-LL",
    "ACCESS-ESM1-5",
    "CNRM-ESM2-1",
]
N_YEARS = 140


def load_tas_series(filepath: str, target_years: int = N_YEARS) -> np.ndarray:
    """Loads CSV series, converts K to °C if needed, and standardizes to 140 annual values."""
    df = pd.read_csv(filepath)
    val_col = "tas" if "tas" in df.columns else df.select_dtypes(include=[np.number]).columns[-1]
    vals = df[val_col].dropna().values.astype(float)

    if np.nanmean(vals) > 150.0:
        vals = vals - 273.15

    if len(vals) > target_years * 10:
        days_per_yr = 360 if (len(vals) % 360 == 0 and len(vals) % 365 != 0) else 365
        vals = np.array([
            np.median(vals[yr * days_per_yr : (yr + 1) * days_per_yr])
            for yr in range(target_years)
        ])
    return vals[:target_years]


def plot_individual_hysteresis(
    models: list[str],
    co2_up: np.ndarray,
    co2_down: np.ndarray,
    df_up_sm: pd.DataFrame,
    df_down_sm: pd.DataFrame,
) -> None:
    """Plots 4x2 grid of 10-year smoothed temperature vs. CO2 concentration."""
    fig, axes = plt.subplots(4, 2, figsize=(16, 20), dpi=150)
    axes_flat = axes.flatten()
    peak_co2 = co2_up[-1]

    for i, model in enumerate(models):
        ax = axes_flat[i]
        ax.plot(co2_up, df_up_sm[model], color="firebrick", lw=2.4, label="Ramp-Up (1% CO2 yr⁻¹)")
        ax.plot(co2_down, df_down_sm[model], color="royalblue", lw=2.4, label="Ramp-Down (1% CDR yr⁻¹)")

        ax.scatter(co2_up[0], df_up_sm[model].iloc[0], color="black", s=55, zorder=5, label="Pre-Industrial Start (~285 ppm)")
        ax.scatter(peak_co2, df_up_sm[model].iloc[-1], color="purple", s=55, zorder=5, label="Peak Warming (~1145 ppm)")
        ax.scatter(co2_down[-1], df_down_sm[model].iloc[-1], color="teal", s=55, zorder=5, label="Restored CDR (~285 ppm)")

        ax.set_title(f"{model} — Temperature vs. CO2 Hysteresis", fontsize=11, fontweight="bold", pad=8)
        ax.set_xlabel("Atmospheric CO2 Concentration [ppm]", fontsize=9.5, fontweight="bold")
        ax.set_ylabel("European Mean Temperature [°C]", fontsize=9.5, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend(loc="best", frameon=True, fontsize=8)

    for j in range(len(models), len(axes_flat)):
        axes_flat[j].axis("off")

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "tas_models_co2_hysteresis.png"), dpi=300)
    plt.close(fig)


def plot_individual_timelines(
    models: list[str],
    df_up: pd.DataFrame,
    df_down: pd.DataFrame,
    df_up_sm: pd.DataFrame,
    df_down_sm: pd.DataFrame,
) -> None:
    """Plots 4x2 grid of 280-year sequential raw and smoothed temperature trajectories."""
    fig, axes = plt.subplots(4, 2, figsize=(16, 20), dpi=150)
    axes_flat = axes.flatten()
    t_up = np.arange(1, N_YEARS + 1)
    t_down = np.arange(N_YEARS + 1, 2 * N_YEARS + 1)

    for i, model in enumerate(models):
        ax = axes_flat[i]
        ax.plot(t_up, df_up[model].values, color="firebrick", alpha=0.25, lw=1.0, label="Ramp-Up Annual (Raw)")
        ax.plot(t_down, df_down[model].values, color="royalblue", alpha=0.25, lw=1.0, label="Ramp-Down Annual (Raw)")
        ax.plot(t_up, df_up_sm[model].values, color="firebrick", lw=2.4, label="Ramp-Up (10-yr Median)")
        ax.plot(t_down, df_down_sm[model].values, color="royalblue", lw=2.4, label="Ramp-Down (10-yr Median)")
        ax.axvline(x=N_YEARS, color="purple", linestyle="--", lw=1.8, label="CDR Turnaround (Year 140, 4×CO2)")

        ax.set_title(f"{model} — 280-Year Sequential Temperature Evolution", fontsize=11, fontweight="bold", pad=8)
        ax.set_xlabel("Simulation Year [1–140: 1% CO2 | 141–280: 1% CDR]", fontsize=9.5, fontweight="bold")
        ax.set_ylabel("European Mean Temperature [°C]", fontsize=9.5, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend(loc="best", frameon=True, fontsize=8)

    for j in range(len(models), len(axes_flat)):
        axes_flat[j].axis("off")

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "tas_models_280yr_timeline.png"), dpi=300)
    plt.close(fig)


def plot_ensemble_figures(
    models: list[str],
    co2_up: np.ndarray,
    co2_down: np.ndarray,
    df_up_sm: pd.DataFrame,
    df_down_sm: pd.DataFrame,
) -> None:
    """Plots multi-model ensemble median and IQR vs. CO2 and across the 280-year timeline."""
    peak_co2 = co2_up[-1]
    t_up = np.arange(1, N_YEARS + 1)
    t_down = np.arange(N_YEARS, 2 * N_YEARS + 1)
    t_full = np.arange(1, 2 * N_YEARS + 1)

    ens_up_med = df_up_sm.median(axis=1).values
    ens_up_q25 = df_up_sm.quantile(0.25, axis=1).values
    ens_up_q75 = df_up_sm.quantile(0.75, axis=1).values

    ens_down_med = np.concatenate([[ens_up_med[-1]], df_down_sm.median(axis=1).values])
    ens_down_q25 = np.concatenate([[ens_up_q25[-1]], df_down_sm.quantile(0.25, axis=1).values])
    ens_down_q75 = np.concatenate([[ens_up_q75[-1]], df_down_sm.quantile(0.75, axis=1).values])

    # 1. Ensemble CO2 Buffer
    fig, ax = plt.subplots(figsize=(10.5, 6.5), dpi=150)
    for model in models:
        ax.plot(co2_up, df_up_sm[model], color="firebrick", alpha=0.18, lw=1.2)
        ax.plot(co2_down, df_down_sm[model], color="royalblue", alpha=0.18, lw=1.2)

    ax.plot(co2_up, ens_up_med, color="firebrick", lw=2.8, label="Ensemble Median: Ramp-Up (1% CO2 yr⁻¹)")
    ax.fill_between(co2_up, ens_up_q25, ens_up_q75, color="firebrick", alpha=0.20, label="Ensemble Spread (Q25–Q75 Up)")
    ax.plot(co2_down, ens_down_med[1:], color="royalblue", lw=2.8, label="Ensemble Median: Ramp-Down (1% CDR yr⁻¹)")
    ax.fill_between(co2_down, ens_down_q25[1:], ens_down_q75[1:], color="royalblue", alpha=0.20, label="Ensemble Spread (Q25–Q75 Down)")

    ax.scatter(co2_up[0], ens_up_med[0], color="black", s=65, zorder=6, label="Pre-Industrial Start (~285 ppm)")
    ax.scatter(peak_co2, ens_up_med[-1], color="purple", s=65, zorder=6, label="Peak Warming Turnaround (~1145 ppm)")
    ax.scatter(co2_down[-1], ens_down_med[-1], color="teal", s=65, zorder=6, label="Restored CDR State (~285 ppm)")

    ax.set_title("European Temperature Reversibility: Multi-Model Ensemble Buffer vs. CO2", fontsize=13, fontweight="bold", pad=10)
    ax.set_xlabel("Atmospheric CO2 Concentration [ppm]", fontsize=11, fontweight="bold")
    ax.set_ylabel("European Mean Temperature [°C]", fontsize=11, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.55)
    ax.legend(loc="best", frameon=True, fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "tas_ensemble_co2_hysteresis.png"), dpi=300)
    plt.close(fig)

    # 2. Ensemble 280-Year Timeline
    fig, ax = plt.subplots(figsize=(13, 6.5), dpi=150)
    for model in models:
        m_seq = np.concatenate([df_up_sm[model].values, df_down_sm[model].values])
        ax.plot(t_full, m_seq, color="gray", alpha=0.25, lw=1.0)
    ax.plot([], [], color="gray", alpha=0.5, lw=1.0, label="Individual Models (10-yr Rolling Median)")

    ax.plot(t_up, ens_up_med, color="firebrick", lw=2.6, label="Ensemble Median: Ramp-Up (1% CO2 yr⁻¹)")
    ax.fill_between(t_up, ens_up_q25, ens_up_q75, color="firebrick", alpha=0.20, edgecolor="none", label="Ensemble Spread (Q25–Q75 Up)")
    ax.plot(t_down, ens_down_med, color="royalblue", lw=2.6, label="Ensemble Median: Ramp-Down (1% CDR yr⁻¹)")
    ax.fill_between(t_down, ens_down_q25, ens_down_q75, color="royalblue", alpha=0.20, edgecolor="none", label="Ensemble Spread (Q25–Q75 Down)")
    ax.axvline(x=N_YEARS, color="purple", linestyle="--", lw=1.8, label="CDR Peak Turnaround (Year 140, 4×CO2)")

    ax.set_xlim(1, 2 * N_YEARS)
    ax.set_title("European Temperature Reversibility: 280-Year Sequential Ensemble Timeline", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Simulation Year (Years 1–140: 1% CO2 Ramp-Up | Years 141–280: 1% CDR Ramp-Down)", fontsize=11, fontweight="bold")
    ax.set_ylabel("European Mean Temperature [°C]", fontsize=11, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.55)
    ax.legend(loc="best", frameon=True, fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "tas_ensemble_280yr_timeline.png"), dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    df_up = pd.DataFrame({
        m: load_tas_series(os.path.join(DATA_DIR, f"{m}_tas_day_up.csv"))
        for m in MODELS
    })
    df_down = pd.DataFrame({
        m: load_tas_series(os.path.join(DATA_DIR, f"{m}_tas_day_down.csv"))
        for m in MODELS
    })

    df_up_sm = df_up.rolling(window=10, min_periods=1).median()
    df_down_sm = df_down.rolling(window=10, min_periods=1).median()

    co2_up = 284.7 * (1.01 ** np.arange(N_YEARS))
    co2_down = co2_up[-1] * (0.99 ** np.arange(N_YEARS))

    plot_individual_hysteresis(MODELS, co2_up, co2_down, df_up_sm, df_down_sm)
    plot_individual_timelines(MODELS, df_up, df_down, df_up_sm, df_down_sm)
    plot_ensemble_figures(MODELS, co2_up, co2_down, df_up_sm, df_down_sm)
    print(f"All 4 temperature trajectory figures saved to {FIG_DIR}.")
