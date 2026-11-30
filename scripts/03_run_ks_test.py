"""Run two-sample Kolmogorov-Smirnov (K-S) tests across all climate variables.

Aligns the 140-year Ramp-Up (1pctCO2) and reversed Ramp-Down (1pctCO2-cdr)
trajectories at equivalent instantaneous CO2 concentrations, evaluates four
forcing regimes (Low, Mid, High, and Full Cycle), and exports summary tables
for individual ESMs and the Multi-Model Ensemble.
"""

import os
import numpy as np
import pandas as pd
from scipy import stats

# Configuration
BASE_DATA_DIR = os.getenv("BASE_DATA_DIR", "./data")
OUT_DIR = os.getenv("OUT_DIR", "./results/ks_tests")
os.makedirs(OUT_DIR, exist_ok=True)

N_YEARS = 140

FORCING_WINDOWS = {
    "Low CO2 (1.0x - 1.5x, Yrs 1-40)": slice(0, 40),
    "Mid CO2 (1.5x - 2.5x, Yrs 41-90)": slice(40, 90),
    "High CO2 (2.5x - 4.0x, Yrs 91-140)": slice(90, 140),
    "Full Cycle (1.0x - 4.0x, Yrs 1-140)": slice(0, 140),
}

VARIABLE_CONFIGS = {
    "pr": {
        "title": "PRECIPITATION (pr)",
        "data_subdir": "precipitation",
        "models": ["CESM2", "UKESM1-0-LL", "CanESM5", "GFDL-ESM4"],
        "up_pattern": "{model}_pr_up.csv",
        "down_pattern": "{model}_pr_down.csv",
        "val_col": "pr",
        "unit": "mm/d",
        "decimals": 3,
        "include_hyst_sign": False,
        "out_csv": "precipitation_ks_test_results.csv",
    },
    "tas": {
        "title": "DAILY NEAR-SURFACE TEMPERATURE (tas, day)",
        "data_subdir": "temperature",
        "models": [
            "CanESM5",
            "GFDL-ESM4",
            "MIROC-ES2L",
            "NorESM2-LM",
            "UKESM1-0-LL",
            "ACCESS-ESM1-5",
            "CNRM-ESM2-1",
        ],
        "up_pattern": "{model}_tas_day_up.csv",
        "down_pattern": "{model}_tas_day_down.csv",
        "val_col": "tas",
        "unit": "°C",
        "decimals": 2,
        "include_hyst_sign": True,
        "out_csv": "tas_day_ks_test_results.csv",
    },
    "mrso": {
        "title": "SOIL MOISTURE (mrso)",
        "data_subdir": "soil_moisture",
        "models": ["GFDL-ESM4", "CNRM-ESM2-1"],
        "up_pattern": "{model}_mrso_up.csv",
        "down_pattern": "{model}_mrso_down.csv",
        "val_col": "mrso",
        "unit": "kg/m²",
        "decimals": 2,
        "include_hyst_sign": False,
        "out_csv": "mrso_ks_test_results.csv",
    },
    "mrro": {
        "title": "TOTAL RUNOFF (mrro)",
        "data_subdir": "runoff",
        "models": ["CanESM5", "CNRM-ESM2-1", "GFDL-ESM4", "NorESM2-LM"],
        "up_pattern": "{model}_mrro_up.csv",
        "down_pattern": "{model}_mrro_down.csv",
        "val_col": "mrro",
        "unit": "mm/d",
        "decimals": 3,
        "include_hyst_sign": False,
        "out_csv": "mrro_ks_test_results.csv",
    },
    "rx5day": {
        "title": "EXTREME 5-DAY RAINFALL (Rx5day)",
        "data_subdir": "rx5day",
        "models": ["CESM2", "UKESM1-0-LL", "CanESM5", "GFDL-ESM4"],
        "up_pattern": "{model}_up_rx5day.csv",
        "down_pattern": "{model}_down_rx5day.csv",
        "val_col": "rx5day",
        "unit": "mm",
        "decimals": 2,
        "include_hyst_sign": False,
        "out_csv": "rx5day_ks_test_results.csv",
    },
}


def load_variable_dataframes(cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Loads cached Ramp-Up and Ramp-Down CSVs for all configured models."""
    var_dir = os.path.join(BASE_DATA_DIR, cfg["data_subdir"])
    up_dict = {}
    down_dict = {}

    for model in cfg["models"]:
        up_path = os.path.join(var_dir, cfg["up_pattern"].format(model=model))
        down_path = os.path.join(var_dir, cfg["down_pattern"].format(model=model))

        if not (os.path.exists(up_path) and os.path.exists(down_path)):
            raise FileNotFoundError(
                f"Missing input CSVs for {model}: expected {up_path} and {down_path}"
            )

        df_u = pd.read_csv(up_path)
        df_d = pd.read_csv(down_path)

        col_u = cfg["val_col"] if cfg["val_col"] in df_u.columns else df_u.columns[-1]
        col_d = cfg["val_col"] if cfg["val_col"] in df_d.columns else df_d.columns[-1]

        up_dict[model] = df_u[col_u].values[:N_YEARS]
        down_dict[model] = df_d[col_d].values[:N_YEARS]

    return pd.DataFrame(up_dict), pd.DataFrame(down_dict)


def run_ks_analysis(df_up: pd.DataFrame, df_down: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Computes two-sample K-S statistics and directional shift metrics across windows."""
    common_models = [
        m for m in cfg["models"] if m in df_up.columns and m in df_down.columns
    ]
    n_yrs = min(len(df_up), len(df_down), N_YEARS)
    dec = cfg["decimals"]
    unit = cfg["unit"]

    eval_up = {m: df_up[m].values[:n_yrs] for m in common_models}
    eval_down = {m: df_down[m].values[:n_yrs] for m in common_models}

    eval_up["Multi-Model Ensemble"] = df_up[common_models].iloc[:n_yrs].median(axis=1).values
    eval_down["Multi-Model Ensemble"] = df_down[common_models].iloc[:n_yrs].median(axis=1).values

    results = []
    for target in common_models + ["Multi-Model Ensemble"]:
        up_series = eval_up[target]
        # Reverse Ramp-Down index so index 0 aligns with ~284.7 ppm and index 139 with ~1145 ppm
        down_aligned = eval_down[target][::-1]

        for win_label, win_slice in FORCING_WINDOWS.items():
            vals_up = up_series[win_slice]
            vals_down = down_aligned[win_slice]

            vals_up = vals_up[~np.isnan(vals_up)]
            vals_down = vals_down[~np.isnan(vals_down)]

            ks_stat, ks_pval = stats.ks_2samp(vals_down, vals_up)

            mean_up = float(np.mean(vals_up))
            mean_down = float(np.mean(vals_down))
            diff_mean = mean_down - mean_up

            median_up = float(np.median(vals_up))
            median_down = float(np.median(vals_down))
            diff_median = median_down - median_up

            row = {
                "Model / Entity": target,
                "Forcing Window": win_label,
                f"Mean Up ({unit})": round(mean_up, dec),
                f"Mean Down ({unit})": round(mean_down, dec),
                "ΔMean (Down - Up)": round(diff_mean, dec),
                "ΔMedian (Down - Up)": round(diff_median, dec),
            }

            if cfg["include_hyst_sign"]:
                if round(diff_mean, dec) > 0:
                    hyst_sign = "Positive (ΔMean > 0)"
                elif round(diff_mean, dec) < 0:
                    hyst_sign = "Negative (ΔMean < 0)"
                else:
                    hyst_sign = "Neutral (ΔMean = 0)"
                row["Hysteresis Sign"] = hyst_sign

            row.update({
                "KS D-stat": round(float(ks_stat), 4),
                "p-value": f"{ks_pval:.4e}",
                "Significant (α=0.05)": (
                    "Yes (Distinct)" if ks_pval < 0.05 else "No (Reversible)"
                ),
            })
            results.append(row)

    return pd.DataFrame(results)


if __name__ == "__main__":
    pd.set_option("display.max_rows", 60)
    pd.set_option("display.width", 1200)

    for var_key, config in VARIABLE_CONFIGS.items():
        try:
            df_u, df_d = load_variable_dataframes(config)
        except FileNotFoundError as exc:
            print(f"[SKIP] {config['title']}: {exc}")
            continue

        df_summary = run_ks_analysis(df_u, df_d, config)
        out_path = os.path.join(OUT_DIR, config["out_csv"])
        df_summary.to_csv(out_path, index=False)

        print("\n" + "=" * 100)
        print(f"TWO-SAMPLE KOLMOGOROV-SMIRNOV TEST: {config['title']} (RAMP-UP vs. RAMP-DOWN)")
        print("=" * 100)
        print(df_summary.to_string(index=False))
        print(f"--> Saved to '{out_path}'")
