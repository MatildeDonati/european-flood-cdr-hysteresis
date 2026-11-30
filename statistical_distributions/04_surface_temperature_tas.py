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

CACHE_DIR = get_cache_dir("CMIP6_TAS_3Eras_Stats")

MODELS = [
    "CanESM5",
    "MIROC-ES2L",
    "ACCESS-ESM1-5",
    "GFDL-ESM4",
    "CNRM-ESM2-1",
    "NorESM2-LM",
    "UKESM1-0-LL",
]
TABLE_ID = "day"
VARIABLE = "tas"

X_PDF = np.linspace(-35.0, 45.0, 400)
X_CDF = np.linspace(-35.0, 45.0, 400)


def load_model_experiment_tas(col, model_name, exp_id):
    """Queries Pangeo CMIP6 Zarr catalog and streams daily European tas (°C)."""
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

    da = ds[VARIABLE] - 273.15  # Kelvin -> °C
    da_eu = crop_europe(da)

    years = np.array([t.year for t in da_eu.time.values])
    unique_yrs = np.unique(years)
    if len(unique_yrs) > 140:
        da_eu = da_eu.isel(time=np.isin(years, unique_yrs[:140]))

    return da_eu


def main():
    print("Opening Pangeo CMIP6 Zarr Catalog...")
    col = intake.open_esm_datastore("https://storage.googleapis.com/cmip6/pangeo-cmip6.json")

    all_results = {}
    summary_rows = []

    for model in MODELS:
        print(f"\n{'=' * 65}\nPROCESSING DAILY SURFACE TEMPERATURE (tas): {model}\n{'=' * 65}")
        cache_file = os.path.join(CACHE_DIR, f"{model}_tas_3Eras_PixelKDE.npz")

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
            da_up = load_model_experiment_tas(col, model, "1pctCO2")
            da_dn = load_model_experiment_tas(col, model, "1pctCO2-cdr")

            era_slices = {
                "Baseline": slice_30yr_era_by_year(da_up, 0, 30),
                "Peak": slice_30yr_era_by_year(da_up, 110, 140),
                "CDR": slice_30yr_era_by_year(da_dn, 110, 140),
            }

            all_results[model] = {}
            save_dict = {}

            for era_name, da_slice in era_slices.items():
                print(f"   Computing pixel-by-pixel moments & KDE for {era_name}...")
                arr_3d = da_slice.values.astype(np.float64)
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
                "Mean (°C)": r["Mean"],
                "Median (°C)": r["Median"],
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
            "Mean (°C)": mme_stats["Mean"],
            "Median (°C)": mme_stats["Median"],
            "Skewness": mme_stats["Skewness"],
            "Kurtosis (Excess)": mme_stats["Kurtosis"],
        })

    df_summary = pd.DataFrame(summary_rows)
    print("\n" + "=" * 95)
    print("EUROPE DAILY SURFACE TEMPERATURE (tas) — PIXELWISE MOMENTS ACROSS 3 CLIMATOLOGICAL ERAS")
    print("=" * 95)
    print(df_summary.to_string(index=False, float_format=lambda x: f"{x:8.4f}"))

    for entity in valid_models + ["Multi-Model Ensemble"]:
        plot_pdf_cdf_panel(
            entity_name=f"{entity} — Daily Near-Surface Temperature (tas)",
            res_dict=all_results[entity],
            x_pdf=X_PDF,
            x_cdf=X_CDF,
            xlabel="Daily Near-Surface Air Temperature (°C)",
            xlim=(-25, 38),
            med_fmt=".2f",
            legend_loc_pdf="upper left",
        )


if __name__ == "__main__":
    main()
