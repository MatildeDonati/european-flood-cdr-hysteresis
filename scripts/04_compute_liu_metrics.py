"""Compute Liu et al. (2025) Hysteresis (Hs) and Reversibility Degree (Rd) metrics.

Evaluates 1D European area-weighted Ramp-Up (1pctCO2) and Ramp-Down (1pctCO2-cdr)
trajectories across all five climate variables (pr, rx5day, mrso, mrro, tas),
exporting both clean summary tables and exact algebraic decompositions.
"""

import glob
import os
import numpy as np
import pandas as pd

# Configuration
BASE_DATA_DIR = os.getenv("BASE_DATA_DIR", "./data")
OUT_DIR = os.getenv("OUT_DIR", "./results/liu_metrics")
os.makedirs(OUT_DIR, exist_ok=True)

N_YEARS = 140
TRAPZ = getattr(np, "trapezoid", getattr(np, "trapz", None))
CO2_AXIS = 284.7 * (1.01 ** np.arange(N_YEARS))

VAR_CONFIG = {
    "pr": {
        "title": "Daily Precipitation (pr)",
        "folders": [os.path.join(BASE_DATA_DIR, "precipitation"), BASE_DATA_DIR],
        "models": ["CESM2", "UKESM1-0-LL", "CanESM5", "GFDL-ESM4"],
        "method": "pr_mrro",
    },
    "rx5day": {
        "title": "Annual Max 5-Day Rainfall (Rx5day)",
        "folders": [os.path.join(BASE_DATA_DIR, "rx5day"), BASE_DATA_DIR],
        "models": ["CESM2", "UKESM1-0-LL", "CanESM5", "GFDL-ESM4"],
        "method": "rx5day",
    },
    "mrso": {
        "title": "Total Soil Moisture (mrso)",
        "folders": [os.path.join(BASE_DATA_DIR, "soil_moisture"), BASE_DATA_DIR],
        "models": ["CNRM-ESM2-1", "GFDL-ESM4"],
        "method": "mrso",
    },
    "mrro": {
        "title": "Total Runoff (mrro)",
        "folders": [os.path.join(BASE_DATA_DIR, "runoff"), BASE_DATA_DIR],
        "models": ["CanESM5", "CNRM-ESM2-1", "GFDL-ESM4", "NorESM2-LM"],
        "method": "pr_mrro",
    },
    "tas": {
        "title": "Daily Near-Surface Air Temperature (tas)",
        "folders": [os.path.join(BASE_DATA_DIR, "temperature"), BASE_DATA_DIR],
        "models": [
            "CanESM5",
            "GFDL-ESM4",
            "MIROC-ES2L",
            "NorESM2-LM",
            "UKESM1-0-LL",
            "ACCESS-ESM1-5",
            "CNRM-ESM2-1",
        ],
        "method": "tas",
    },
}


def load_var_series(folders: list[str], models: list[str], var: str) -> tuple[dict, dict]:
    """Discovers and loads 140-year Ramp-Up and Ramp-Down series from cached CSVs."""
    up_dict, dn_dict = {}, {}

    for folder in folders:
        if not os.path.exists(folder):
            continue
        multi_up = glob.glob(os.path.join(folder, "**", f"*{var}*up*.csv"), recursive=True)
        multi_dn = glob.glob(os.path.join(folder, "**", f"*{var}*down*.csv"), recursive=True)
        if multi_up and multi_dn:
            df_u = pd.read_csv(multi_up[0])
            df_d = pd.read_csv(multi_dn[0])
            for m in models:
                if m in df_u.columns and m in df_d.columns:
                    up_dict[m] = df_u[m].dropna().values[:N_YEARS]
                    dn_dict[m] = df_d[m].dropna().values[:N_YEARS]
            if len(up_dict) == len(models):
                return up_dict, dn_dict

    for m in models:
        for phase, target_dict in [("up", up_dict), ("down", dn_dict)]:
            patterns = [
                f"{m}_{var}_{phase}.csv",
                f"{m}_{phase}_{var}.csv",
                f"{m}_*{var}*_{phase}.csv",
                f"{m}_{phase}_*{var}*.csv",
            ]
            found = None
            for folder in folders:
                if not os.path.exists(folder):
                    continue
                for pat in patterns:
                    matches = glob.glob(os.path.join(folder, "**", pat), recursive=True)
                    if matches:
                        found = matches[0]
                        break
                if found:
                    break

            if found:
                df = pd.read_csv(found)
                val_cols = [c for c in df.columns if c.lower() not in ("year", "co2", "time", "unnamed: 0")]
                vals = df[val_cols[0]].dropna().values.astype(float)
                if var == "tas" and np.nanmean(vals) > 150.0:
                    vals = vals - 273.15
                target_dict[m] = vals[:N_YEARS]

    return up_dict, dn_dict


def compute_liu_decomposition(up_series: np.ndarray, down_series: np.ndarray, method: str) -> dict:
    """Computes Liu et al. (2025) Hs and Rd along with exact numerator/denominator terms."""
    n = min(len(up_series), len(down_series), N_YEARS)
    up = np.asarray(up_series[:n], dtype=float)
    dn = np.asarray(down_series[:n], dtype=float)

    if method in ("pr_mrro", "rx5day"):
        baseline = np.mean(up[:30])
        x_up = up - baseline
        x_down = dn - baseline
        x_down_aligned = x_down[::-1]

        hs_num = float(np.sum(x_down_aligned - x_up))
        hs_den = float(np.sum(x_up))
        hs = hs_num / hs_den if abs(hs_den) > 1e-12 else np.nan

        if method == "rx5day":
            x_peak = float(np.mean(x_up[-10:]))
            x_restored = float(np.mean(x_down[-10:]))
        else:
            x_peak = float(x_up[-1])
            x_restored = float(x_down[-1])

        rd = 1.0 - (x_restored / x_peak) if abs(x_peak) > 1e-6 else np.nan

    elif method == "tas":
        t_base = float(np.mean(up[:30]))
        t_peak = float(np.mean(up[110:140]))
        t_restored = float(np.mean(dn[110:140]))

        x_peak = t_peak - t_base
        x_restored = t_restored - t_base
        denom = abs(x_peak) if abs(x_peak) > 1e-5 else 1.0

        t_down_aligned = dn[::-1]
        co2_sub = CO2_AXIS[:n]
        co2_span = float(co2_sub[-1] - co2_sub[0])

        hs_num = float(TRAPZ(t_down_aligned - up, x=co2_sub))
        hs_den = denom * co2_span
        hs = hs_num / hs_den
        rd = 1.0 - (x_restored / x_peak) if abs(x_peak) > 1e-5 else 1.0

    elif method == "mrso":
        base_up = float(np.mean(up[:30]))
        peak_up = float(np.mean(up[110:140]))
        restored_dn = float(np.mean(dn[110:140]))

        x_peak = peak_up - base_up
        x_restored = restored_dn - base_up
        denom = abs(x_peak) if abs(x_peak) > 1e-5 else 1.0

        hs_num = float(np.mean(dn[::-1] - up))
        hs_den = denom
        hs = hs_num / hs_den
        rd = 1.0 - (x_restored / x_peak) if abs(x_peak) > 1e-5 else np.nan

    else:
        raise ValueError(f"Unknown metric method: {method}")

    return {
        "Hs_Numerator": hs_num,
        "Hs_Denominator": hs_den,
        "Hysteresis Metric (Hs)": hs,
        "Rd_Numerator (x_restored)": x_restored,
        "Rd_Recovered (x_peak - x_rest)": x_peak - x_restored,
        "Rd_Denominator (x_peak)": x_peak,
        "Reversibility Degree (Rd)": rd,
    }


if __name__ == "__main__":
    pd.set_option("display.max_rows", 60)
    pd.set_option("display.width", 1400)

    all_decomp_rows = []

    for var_key, cfg in VAR_CONFIG.items():
        up_dict, dn_dict = load_var_series(cfg["folders"], cfg["models"], var_key)
        common = [m for m in cfg["models"] if m in up_dict and m in dn_dict]

        if not common:
            print(f"[SKIP] {cfg['title']}: no matching CSV files found in {cfg['folders']}")
            continue

        var_rows = []
        for m in common:
            res = compute_liu_decomposition(up_dict[m], dn_dict[m], cfg["method"])
            row = {"Variable": var_key, "Model / Ensemble": m, **res}
            var_rows.append(row)
            all_decomp_rows.append(row)

        min_len = min(len(up_dict[m]) for m in common)
        ens_up = np.median([up_dict[m][:min_len] for m in common], axis=0)
        ens_dn = np.median([dn_dict[m][:min_len] for m in common], axis=0)
        res_ens = compute_liu_decomposition(ens_up, ens_dn, cfg["method"])

        ens_row = {"Variable": var_key, "Model / Ensemble": "Multi-Model Ensemble", **res_ens}
        var_rows.append(ens_row)
        all_decomp_rows.append(ens_row)

        df_var_summary = pd.DataFrame(var_rows)[
            ["Model / Ensemble", "Hysteresis Metric (Hs)", "Reversibility Degree (Rd)"]
        ]
        summary_csv = os.path.join(OUT_DIR, f"{var_key}_liu_metrics_summary.csv")
        df_var_summary.to_csv(summary_csv, index=False)

        print("\n" + "=" * 85)
        print(f"LIU ET AL. (2025) METRICS: {cfg['title']}")
        print("=" * 85)
        print(df_var_summary.round(4).to_string(index=False))

    if all_decomp_rows:
        df_exact = pd.DataFrame(all_decomp_rows)
        decomp_csv = os.path.join(OUT_DIR, "Liu2025_Exact_Hs_Rd_Decomposition.csv")
        df_exact.to_csv(decomp_csv, index=False)
        print(f"\n--> Saved full algebraic decomposition across all variables to '{decomp_csv}'")
