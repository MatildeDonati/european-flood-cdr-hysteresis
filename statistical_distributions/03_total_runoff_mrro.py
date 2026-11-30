import os
import intake
import fsspec
import requests
import numpy as np
import pandas as pd
import xarray as xr
from scipy import stats

from utils import (
    get_cache_dir,
    crop_europe,
    safe_download,
    slice_30yr_era_by_year,
    plot_pdf_cdf_panel,
)

CACHE_DIR = get_cache_dir("CMIP6_MRRO_3Eras_Stats")

MODELS = ["CanESM5", "GFDL-ESM4", "CNRM-ESM2-1", "NorESM2-LM"]
TABLE_ID = "day"
VARIABLE = "mrro"

# Empirical histogram bin edges for zero-inflated daily runoff (mm/day)
BIN_EDGES = np.linspace(0.0, 15.0, 301)
X_MID = 0.5 * (BIN_EDGES[:-1] + BIN_EDGES[1:])

ESGF_NODES = [
    "https://esgf-node.llnl.gov/esg-search/search",
    "https://esgf-data.dkrz.de/esg-search/search",
    "https://esgf-node.ipsl.upmc.fr/esg-search/search",
    "https://esgf.ceda.ac.uk/esg-search/search",
]


def compute_pixelwise_hist_dist(data_3d, lats, bin_edges):
    """
    Computes pixelwise Mean, Median, Skewness, Kurtosis, Empirical Histogram PDF,
    and ECDF for zero-inflated daily runoff (mrro), then aggregates via cos(lat).
    """
    n_time, n_lat, n_lon = data_3d.shape
    x_mid = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    lat_weights = np.cos(np.deg2rad(lats))[:, None]
    weights_2d = np.broadcast_to(lat_weights, (n_lat, n_lon))

    pix_mean = np.nanmean(data_3d, axis=0)
    pix_median = np.nanmedian(data_3d, axis=0)
    pix_std = np.nanstd(data_3d, axis=0)

    valid_cells = np.isfinite(pix_mean)
    valid_var = valid_cells & (pix_std > 1e-8)

    pix_skew = np.full((n_lat, n_lon), np.nan, dtype=np.float64)
    pix_kurt = np.full((n_lat, n_lon), np.nan, dtype=np.float64)

    agg_pdf = np.zeros_like(x_mid, dtype=np.float64)
    agg_cdf = np.zeros_like(x_mid, dtype=np.float64)
    w_sum_dist = 0.0

    for i in range(n_lat):
        w_i = np.cos(np.deg2rad(lats[i]))
        for j in range(n_lon):
            if not valid_cells[i, j]:
                continue
            ts = data_3d[:, i, j]
            ts = ts[np.isfinite(ts)]
            if len(ts) < 10:
                continue

            if valid_var[i, j]:
                pix_skew[i, j] = stats.skew(ts, bias=True)
                pix_kurt[i, j] = stats.kurtosis(ts, fisher=True, bias=True)

            w_sum_dist += w_i
            hist_dens, _ = np.histogram(np.clip(ts, bin_edges[0], bin_edges[-1]), bins=bin_edges, density=True)
            ecdf = np.searchsorted(np.sort(ts), x_mid, side="right") / len(ts)
            agg_pdf += w_i * hist_dens
            agg_cdf += w_i * ecdf

    m_mask = np.isfinite(pix_mean)
    d_mask = np.isfinite(pix_median)
    s_mask = np.isfinite(pix_skew)
    k_mask = np.isfinite(pix_kurt)

    return {
        "Mean": float(np.sum(pix_mean[m_mask] * weights_2d[m_mask]) / np.sum(weights_2d[m_mask])),
        "Median": float(np.sum(pix_median[d_mask] * weights_2d[d_mask]) / np.sum(weights_2d[d_mask])),
        "Skewness": float(np.sum(pix_skew[s_mask] * weights_2d[s_mask]) / np.sum(weights_2d[s_mask])),
        "Kurtosis": float(np.sum(pix_kurt[k_mask] * weights_2d[k_mask]) / np.sum(weights_2d[k_mask])),
        "PDF": agg_pdf / w_sum_dist,
        "CDF": agg_cdf / w_sum_dist,
    }


def load_pangeo_mrro(col, model_name):
    """Attempts Pangeo Zarr first; returns None if unavailable."""
    q_up = col.search(source_id=model_name, experiment_id="1pctCO2", table_id=TABLE_ID, variable_id=VARIABLE)
    q_dn = col.search(source_id=model_name, experiment_id="1pctCO2-cdr", table_id=TABLE_ID, variable_id=VARIABLE)
    if len(q_up.df) == 0 or len(q_dn.df) == 0:
        return None

    ds_up = xr.open_zarr(fsspec.get_mapper(q_up.df.iloc[0]["zstore"]), consolidated=True)
    ds_dn = xr.open_zarr(fsspec.get_mapper(q_dn.df.iloc[0]["zstore"]), consolidated=True)

    da_up = crop_europe(ds_up[VARIABLE] * 86400.0)
    da_dn = crop_europe(ds_dn[VARIABLE] * 86400.0)

    return {
        "Baseline": slice_30yr_era_by_year(da_up, 0, 30),
        "Peak": slice_30yr_era_by_year(da_up, 110, 140),
        "CDR": slice_30yr_era_by_year(da_dn, 110, 140),
    }


def load_esgf_mrro(model_name):
    """Fallback ESGF downloader for daily mrro."""
    def get_urls(exp_id):
        params = {
            "project": "CMIP6",
            "source_id": model_name,
            "experiment_id": exp_id,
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
                        chosen = "r1i1p1f1" if "r1i1p1f1" in members else members[0]
                        urls = []
                        for d in [x for x in docs if x.get("member_id", [None])[0] == chosen]:
                            for u in d.get("url", []):
                                if "HTTPServer" in u:
                                    urls.append(u.split("|")[0])
                                    break
                        return sorted(list(set(urls)))
            except Exception:
                continue
        return []

    urls_up = get_urls("1pctCO2")
    urls_dn = get_urls("1pctCO2-cdr")
    if not urls_up or not urls_dn:
        raise RuntimeError(f"No Pangeo or ESGF data found for {model_name} mrro")

    def extract_windows(urls, windows):
        out = {k: [] for k in windows}
        for i, url in enumerate(urls):
            tmp = f"/tmp/{model_name}_mrro_{i}.nc"
            if not safe_download(url, tmp):
                continue
            try:
                ds = xr.open_dataset(tmp, use_cftime=True)
                da_eu = crop_europe(ds[VARIABLE] * 86400.0)
                yrs = np.array([t.year for t in da_eu.time.values])
                for name, (y_s, y_e) in windows.items():
                    m = (yrs >= y_s) & (yrs <= y_e)
                    if np.any(m):
                        out[name].append(da_eu.isel(time=m).load())
                ds.close()
            finally:
                if os.path.exists(tmp):
                    os.remove(tmp)
        return {k: xr.concat(v, dim="time") for k, v in out.items() if v}

    p_up = f"/tmp/{model_name}_mrro_p0.nc"
    safe_download(urls_up[0], p_up)
    ds0 = xr.open_dataset(p_up, use_cftime=True)
    y0_up = int(ds0.time.values[0].year)
    ds0.close()
    os.remove(p_up)

    p_dn = f"/tmp/{model_name}_mrro_p1.nc"
    safe_download(urls_dn[0], p_dn)
    ds1 = xr.open_dataset(p_dn, use_cftime=True)
    y0_dn = int(ds1.time.values[0].year)
    ds1.close()
    os.remove(p_dn)

    up_s = extract_windows(urls_up, {"Baseline": (y0_up, y0_up + 29), "Peak": (y0_up + 110, y0_up + 139)})
    dn_s = extract_windows(urls_dn, {"CDR": (y0_dn + 110, y0_dn + 139)})
    return {**up_s, **dn_s}


def main():
    col = intake.open_esm_datastore("https://storage.googleapis.com/cmip6/pangeo-cmip6.json")
    all_results = {}
    summary_rows = []

    for model in MODELS:
        print(f"\n{'=' * 65}\nPROCESSING DAILY TOTAL RUNOFF (mrro): {model}\n{'=' * 65}")
        cache_file = os.path.join(CACHE_DIR, f"{model}_mrro_3Eras_PixelHist.npz")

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
            era_slices = load_pangeo_mrro(col, model) or load_esgf_mrro(model)
            all_results[model] = {}
            save_dict = {}

            for era_name, da_slice in era_slices.items():
                print(f"   Computing pixel-by-pixel moments & empirical histogram for {era_name}...")
                arr_3d = da_slice.values.astype(np.float64)
                arr_3d[arr_3d > 1e10] = np.nan
                arr_3d = np.clip(arr_3d, 0.0, None)
                lats = da_slice.lat.values

                stats_res = compute_pixelwise_hist_dist(arr_3d, lats, BIN_EDGES)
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
                "Mean (mm/d)": r["Mean"],
                "Median (mm/d)": r["Median"],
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
            "Mean (mm/d)": mme_stats["Mean"],
            "Median (mm/d)": mme_stats["Median"],
            "Skewness": mme_stats["Skewness"],
            "Kurtosis (Excess)": mme_stats["Kurtosis"],
        })

    df_summary = pd.DataFrame(summary_rows)
    print("\n" + "=" * 95)
    print("EUROPE DAILY TOTAL RUNOFF (mrro) — PIXELWISE MOMENTS ACROSS 3 CLIMATOLOGICAL ERAS")
    print("=" * 95)
    print(df_summary.to_string(index=False, float_format=lambda x: f"{x:8.4f}"))

    for entity in valid_models + ["Multi-Model Ensemble"]:
        plot_pdf_cdf_panel(
            entity_name=f"{entity} — Daily Total Runoff (mrro)",
            res_dict=all_results[entity],
            x_pdf=X_MID,
            x_cdf=X_MID,
            xlabel="Daily Total Runoff (mm/day)",
            xlim=(0, 6.0),
            med_fmt=".3f",
            legend_loc_pdf="upper right",
        )


if __name__ == "__main__":
    main()
