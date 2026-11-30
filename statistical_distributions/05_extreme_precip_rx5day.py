import os
import intake
import fsspec
import numpy as np
import pandas as pd
import xarray as xr

from utils import (
    get_cache_dir,
    crop_europe,
    slice_30yr_era_by_year,
    compute_pixelwise_kde_dist,
    plot_pdf_cdf_panel,
)

CACHE_DIR = get_cache_dir("CMIP6_RX5DAY_3Eras_Stats")

MODELS = ["CESM2", "UKESM1-0-LL", "CanESM5", "GFDL-ESM4"]
TABLE_ID = "day"
VARIABLE = "pr"

X_PDF = np.linspace(0.0, 220.0, 440)
X_CDF = np.linspace(0.0, 220.0, 440)


def compute_annual_rx5day(da_daily_eu):
    """
    Computes 5-day rolling precipitation totals (mm) and reduces to the annual maximum
    (Rx5day) per calendar year at every European grid cell.
    """
    da_5d = da_daily_eu.rolling(time=5, min_periods=5).sum()
    years = xr.DataArray([t.year for t in da_5d.time.values], coords={"time": da_5d.time}, dims=["time"])
    da_rx5 = da_5d.groupby(years).max(dim="time", skipna=True)
    da_rx5 = da_rx5.rename({"group": "time"})
    return da_rx5


def load_model_rx5day(col, model_name, exp_id):
    """Queries Pangeo CMIP6 daily precipitation and computes annual Rx5day (mm)."""
    query = col.search(
        source_id=model_name,
        experiment_id=exp_id,
        table_id=TABLE_ID,
        variable_id=VARIABLE,
    )
    if len(query.df) == 0:
        raise ValueError(f"No Zarr data found for {model_name} | {exp_id}")

    df_sorted = query.df.sort_values(by=["member_id", "grid_label"])
    selected_member = df_sorted.iloc[0]["member_id"]
    selected_grid = df_sorted.iloc[0]["grid_label"]
    zstore_url = df_sorted.iloc[0]["zstore"]

    print(f"   -> Streaming {model_name} | {exp_id} ({selected_member}, {selected_grid})")
    mapper = fsspec.get_mapper(zstore_url)
    ds = xr.open_zarr(mapper, consolidated=True)

    da = ds[VARIABLE] * 86400.0
    da_eu = crop_europe(da)

    years = np.array([t.year for t in da_eu.time.values])
    unique_yrs = np.unique(years)
    if len(unique_yrs) > 140:
        da_eu = da_eu.isel(time=np.isin(years, unique_yrs[:140]))

    return compute_annual_rx5day(da_eu)


def main():
    print("Opening Pangeo CMIP6 Zarr Catalog...")
    col = intake.open_esm_datastore("https://storage.googleapis.com/cmip6/pangeo-cmip6.json")

    all_results = {}
    summary_rows = []

    for model in MODELS:
        print(f"\n{'=' * 65}\nPROCESSING EXTREME PRECIPITATION (Rx5day): {model}\n{'=' * 65}")
        cache_file = os.path.join(CACHE_DIR, f"{model}_Rx5day_3Eras_PixelKDE.npz")

        if os.path.exists(cache_file):
            print(f"-> Loading cached pixelwise distributions for {model}...")
            loaded = np.load(cache_file)
            all_results[model] = {}
            for era in ["Baseline", "Peak", "CDR"]:
                all_results[model][era] = {
                    "Mean": float(loaded[f"{era}_Mean"]),
                    "Median": float(loaded[f"{era}_Median"]),
                    "Skewness": float(loaded[f"{era}_Skewness"]),
                    "Kurtosis": float(loaded[f"{era}_Kurtosis"]),
                    "PDF": loaded[f"{era}_PDF"],
                    "CDF": loaded[f"{era}_CDF"],
                }
        else:
            rx5_up = load_model_rx5day(col, model, "1pctCO2")
            rx5_dn = load_model_rx5day(col, model, "1pctCO2-cdr")

            era_slices = {
                "Baseline": rx5_up.isel(time=slice(0, 30)),
                "Peak": rx5_up.isel(time=slice(110, 140)),
                "CDR": rx5_dn.isel(time=slice(110, 140)),
            }

            all_results[model] = {}
            save_dict = {}

            for era_name, da_slice in era_slices.items():
                print(f"   Computing pixel-by-pixel moments & KDE for {era_name} (N=30 yrs)...")
                arr_3d = np.clip(da_slice.values.astype(np.float64), 0.0, None)
                lats = da_slice.lat.values

                stats_res = compute_pixelwise_kde_dist(arr_3d, lats, X_PDF)
                all_results[model][era_name] = stats_res
                for k, v in stats_res.items():
                    save_dict[f"{era_name}_{k}"] = v

            np.savez(cache_file, **save_dict)
            print(f"-> Saved pixelwise results to {cache_file}")

        for era in ["Baseline", "Peak", "CDR"]:
            r = all_results[model][era]
            summary_rows.append({
                "Model / Ensemble": model,
                "Era": era,
                "Mean (mm)": r["Mean"],
                "Median (mm)": r["Median"],
                "Skewness": r["Skewness"],
                "Kurtosis (Excess)": r["Kurtosis"],
            })

    valid_models = [m for m in MODELS if m in all_results]
    all_results["Multi-Model Ensemble"] = {}
    for era in ["Baseline", "Peak", "CDR"]:
        mme_stats = {
            "Mean": float(np.mean([all_results[m][era]["Mean"] for m in valid_models])),
            "Median": float(np.mean([all_results[m][era]["Median"] for m in valid_models])),
            "Skewness": float(np.mean([all_results[m][era]["Skewness"] for m in valid_models])),
            "Kurtosis": float(np.mean([all_results[m][era]["Kurtosis"] for m in valid_models])),
            "PDF": np.mean([all_results[m][era]["PDF"] for m in valid_models], axis=0),
            "CDF": np.mean([all_results[m][era]["CDF"] for m in valid_models], axis=0),
        }
        all_results["Multi-Model Ensemble"][era] = mme_stats
        summary_rows.append({
            "Model / Ensemble": "Multi-Model Ensemble",
            "Era": era,
            "Mean (mm)": mme_stats["Mean"],
            "Median (mm)": mme_stats["Median"],
            "Skewness": mme_stats["Skewness"],
            "Kurtosis (Excess)": mme_stats["Kurtosis"],
        })

    df_summary = pd.DataFrame(summary_rows)
    print("\n" + "=" * 95)
    print("EUROPE ANNUAL MAX 5-DAY PRECIPITATION (Rx5day) — PIXELWISE MOMENTS ACROSS 3 ERAS")
    print("=" * 95)
    print(df_summary.to_string(index=False, float_format=lambda x: f"{x:8.4f}"))

    for entity in valid_models + ["Multi-Model Ensemble"]:
        plot_pdf_cdf_panel(
            entity_name=f"{entity} — Extreme 5-Day Precipitation (Rx5day)",
            res_dict=all_results[entity],
            x_pdf=X_PDF,
            x_cdf=X_CDF,
            xlabel="Annual Maximum Consecutive 5-Day Precipitation (mm)",
            xlim=(0, 180),
            med_fmt=".2f",
            legend_loc_pdf="upper right",
        )


if __name__ == "__main__":
    main()
