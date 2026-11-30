import os
import requests
import numpy as np
import pandas as pd
import xarray as xr

from utils import (
    get_cache_dir,
    crop_europe,
    safe_download,
    slice_30yr_era_by_year,
    compute_pixelwise_kde_dist,
    plot_pdf_cdf_panel,
)

CACHE_DIR = get_cache_dir("CMIP6_MRSO_3Eras_Stats")

MODELS = ["CNRM-ESM2-1", "GFDL-ESM4"]
EXPERIMENTS = ["1pctCO2", "1pctCO2-cdr"]
TABLE_ID = "day"
VARIABLE = "mrso"

X_PDF = np.linspace(0.0, 4500.0, 500)
X_CDF = np.linspace(0.0, 4500.0, 500)

ESGF_NODES = [
    "https://esgf-node.llnl.gov/esg-search/search",
    "https://esgf-data.dkrz.de/esg-search/search",
    "https://esgf-node.ipsl.upmc.fr/esg-search/search",
    "https://esgf.ceda.ac.uk/esg-search/search",
]


def query_esgf_files(source_id, experiment_id):
    """Queries ESGF REST API for daily mrso NetCDF file URLs."""
    params = {
        "project": "CMIP6",
        "source_id": source_id,
        "experiment_id": experiment_id,
        "table_id": TABLE_ID,
        "variable_id": VARIABLE,
        "type": "File",
        "format": "application/solr+json",
        "limit": 1000,
        "latest": "true",
    }
    for node in ESGF_NODES:
        try:
            r = requests.get(node, params=params, timeout=20)
            if r.status_code == 200:
                docs = r.json().get("response", {}).get("docs", [])
                if docs:
                    members = sorted(list(set(d["member_id"][0] for d in docs if "member_id" in d)))
                    chosen_member = "r1i1p1f1" if "r1i1p1f1" in members else members[0]
                    filtered = [d for d in docs if d.get("member_id", [None])[0] == chosen_member]
                    urls = []
                    for d in filtered:
                        for u in d.get("url", []):
                            if "HTTPServer" in u:
                                urls.append(u.split("|")[0])
                                break
                    return sorted(list(set(urls)))
        except Exception:
            continue
    return []


def fetch_esgf_3eras_mrso(model_name):
    """Downloads ESGF daily mrso files temporarily, extracts the 3 eras, and cleans up."""
    urls_up = query_esgf_files(model_name, "1pctCO2")
    urls_dn = query_esgf_files(model_name, "1pctCO2-cdr")
    if not urls_up or not urls_dn:
        raise RuntimeError(f"Missing ESGF files for {model_name}")

    def collect_slices(urls, target_ranges):
        collected = {name: [] for name in target_ranges}
        for idx, url in enumerate(urls):
            tmp_nc = f"/tmp/{model_name}_mrso_{idx}.nc"
            if not safe_download(url, tmp_nc):
                continue
            try:
                ds = xr.open_dataset(tmp_nc, use_cftime=True)
                da_eu = crop_europe(ds[VARIABLE])
                years = np.array([t.year for t in da_eu.time.values])
                for era_name, (yr_start, yr_end) in target_ranges.items():
                    mask = (years >= yr_start) & (years <= yr_end)
                    if np.any(mask):
                        collected[era_name].append(da_eu.isel(time=mask).load())
                ds.close()
            finally:
                if os.path.exists(tmp_nc):
                    os.remove(tmp_nc)
        return {k: xr.concat(v, dim="time") for k, v in collected.items() if v}

    # Determine starting calendar year from first file
    tmp0 = f"/tmp/{model_name}_mrso_probe.nc"
    safe_download(urls_up[0], tmp0)
    ds0 = xr.open_dataset(tmp0, use_cftime=True)
    y0_up = int(ds0.time.values[0].year)
    ds0.close()
    os.remove(tmp0)

    tmp1 = f"/tmp/{model_name}_mrso_probe_dn.nc"
    safe_download(urls_dn[0], tmp1)
    ds1 = xr.open_dataset(tmp1, use_cftime=True)
    y0_dn = int(ds1.time.values[0].year)
    ds1.close()
    os.remove(tmp1)

    up_slices = collect_slices(
        urls_up,
        {
            "Baseline": (y0_up, y0_up + 29),
            "Peak": (y0_up + 110, y0_up + 139),
        },
    )
    dn_slices = collect_slices(
        urls_dn,
        {
            "CDR": (y0_dn + 110, y0_dn + 139),
        },
    )
    return {**up_slices, **dn_slices}


def main():
    all_results = {}
    summary_rows = []

    for model in MODELS:
        print(f"\n{'=' * 65}\nPROCESSING DAILY TOTAL SOIL MOISTURE (mrso): {model}\n{'=' * 65}")
        cache_file = os.path.join(CACHE_DIR, f"{model}_mrso_3Eras_PixelKDE.npz")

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
            era_slices = fetch_esgf_3eras_mrso(model)
            all_results[model] = {}
            save_dict = {}

            for era_name, da_slice in era_slices.items():
                print(f"   Computing pixel-by-pixel moments & KDE for {era_name}...")
                arr_3d = da_slice.values.astype(np.float64)
                arr_3d[arr_3d > 1e10] = np.nan
                arr_3d = np.clip(arr_3d, 0.0, None)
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
                "Mean (kg/m²)": r["Mean"],
                "Median (kg/m²)": r["Median"],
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
            "Mean (kg/m²)": mme_stats["Mean"],
            "Median (kg/m²)": mme_stats["Median"],
            "Skewness": mme_stats["Skewness"],
            "Kurtosis (Excess)": mme_stats["Kurtosis"],
        })

    df_summary = pd.DataFrame(summary_rows)
    print("\n" + "=" * 95)
    print("EUROPE DAILY SOIL MOISTURE (mrso) — PIXELWISE MOMENTS ACROSS 3 CLIMATOLOGICAL ERAS")
    print("=" * 95)
    print(df_summary.to_string(index=False, float_format=lambda x: f"{x:8.4f}"))

    for entity in valid_models + ["Multi-Model Ensemble"]:
        xlim = (0, 1800) if entity == "CNRM-ESM2-1" else (0, 4200)
        plot_pdf_cdf_panel(
            entity_name=f"{entity} — Total Soil Moisture (mrso)",
            res_dict=all_results[entity],
            x_pdf=X_PDF,
            x_cdf=X_CDF,
            xlabel="Total Column Soil Moisture (kg/m²)",
            xlim=xlim,
            med_fmt=".1f",
            legend_loc_pdf="upper right",
        )


if __name__ == "__main__":
    main()
