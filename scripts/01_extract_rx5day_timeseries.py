"""Extract 140-year European area-weighted annual Rx5day time series.

Streams 1pctCO2 daily precipitation from Google Cloud Pangeo Zarr and downloads
the first 140 years of 1pctCO2-cdr daily NetCDFs via HTTP, computing the
area-weighted European mean (mm/day) and annual maximum 5-day rolling sum.
"""

import gc
import os
import subprocess
import fsspec
import intake
import numpy as np
import pandas as pd
import xarray as xr

# Configuration
DATA_DIR = os.getenv("DATA_DIR", "./data/rx5day")
os.makedirs(DATA_DIR, exist_ok=True)

MODELS = ["CESM2", "UKESM1-0-LL", "CanESM5", "GFDL-ESM4"]
N_YEARS = 140
LAT_MIN, LAT_MAX = 35.0, 70.0
LON_MIN, LON_MAX = -15.0, 40.0

PANGEO_CATALOG_URL = "https://storage.googleapis.com/cmip6/pangeo-cmip6.json"

# Filtered strictly to files covering the first 140 years of 1pctCO2-cdr
HTTP_URLS_PR_DOWN = {
    "CanESM5": [
        "https://g-52ba3.fd635.8443.data.globus.org/css03_data/CMIP6/CDRMIP/CCCma/CanESM5/1pctCO2-cdr/r1i1p2f1/day/pr/gn/v20190429/pr_day_CanESM5_1pctCO2-cdr_r1i1p2f1_gn_19910101-21901231.nc",
    ],
    "GFDL-ESM4": [
        f"https://g-52ba3.fd635.8443.data.globus.org/css03_data/CMIP6/CDRMIP/NOAA-GFDL/GFDL-ESM4/1pctCO2-cdr/r1i1p1f1/day/pr/gr1/v20180701/pr_day_GFDL-ESM4_1pctCO2-cdr_r1i1p1f1_gr1_{start:04d}0101-{start + 19:04d}1231.nc"
        for start in range(141, 281, 20)
    ],
    "UKESM1-0-LL": [
        "https://esgf-node.ornl.gov/thredds/fileServer/css03_data/CMIP6/CDRMIP/MOHC/UKESM1-0-LL/1pctCO2-cdr/r1i1p1f2/day/pr/gn/v20200425/pr_day_UKESM1-0-LL_1pctCO2-cdr_r1i1p1f2_gn_19900101-20491230.nc",
        "https://esgf-node.ornl.gov/thredds/fileServer/css03_data/CMIP6/CDRMIP/MOHC/UKESM1-0-LL/1pctCO2-cdr/r1i1p1f2/day/pr/gn/v20200425/pr_day_UKESM1-0-LL_1pctCO2-cdr_r1i1p1f2_gn_20500101-21491230.nc",
    ],
    "CESM2": [
        "https://esgf-data.ucar.edu/thredds/fileServer/esg_dataroot/CMIP6/CDRMIP/NCAR/CESM2/1pctCO2-cdr/r1i1p1f1/day/pr/gn/v20190613/pr_day_CESM2_1pctCO2-cdr_r1i1p1f1_gn_00010101-00101231.nc",
        "https://esgf-data.ucar.edu/thredds/fileServer/esg_dataroot/CMIP6/CDRMIP/NCAR/CESM2/1pctCO2-cdr/r1i1p1f1/day/pr/gn/v20190613/pr_day_CESM2_1pctCO2-cdr_r1i1p1f1_gn_00110101-00201231.nc",
        "https://esgf-data.ucar.edu/thredds/fileServer/esg_dataroot/CMIP6/CDRMIP/NCAR/CESM2/1pctCO2-cdr/r1i1p1f1/day/pr/gn/v20190613/pr_day_CESM2_1pctCO2-cdr_r1i1p1f1_gn_00210101-00301231.nc",
        "https://esgf-data.ucar.edu/thredds/fileServer/esg_dataroot/CMIP6/CDRMIP/NCAR/CESM2/1pctCO2-cdr/r1i1p1f1/day/pr/gn/v20190613/pr_day_CESM2_1pctCO2-cdr_r1i1p1f1_gn_00310101-00401231.nc",
        "https://esgf-data.ucar.edu/thredds/fileServer/esg_dataroot/CMIP6/CDRMIP/NCAR/CESM2/1pctCO2-cdr/r1i1p1f1/day/pr/gn/v20190613/pr_day_CESM2_1pctCO2-cdr_r1i1p1f1_gn_00410101-00491231.nc",
        *[
            f"https://esgf-data.ucar.edu/thredds/fileServer/esg_dataroot/CMIP6/CDRMIP/NCAR/CESM2/1pctCO2-cdr/r1i1p1f1/day/pr/gn/v20190613/pr_day_CESM2_1pctCO2-cdr_r1i1p1f1_gn_{start:04d}0101-{start + 9:04d}1231.nc"
            for start in range(50, 140, 10)
        ],
    ],
}


def compute_eu_daily_pr(da_pr: xr.DataArray) -> xr.DataArray:
    """Standardizes longitude, crops to Europe, and returns area-weighted daily pr (mm/day)."""
    if float(da_pr["lon"].max().values) > 180.0:
        da_pr = da_pr.assign_coords(lon=(((da_pr["lon"] + 180.0) % 360.0) - 180.0)).sortby("lon")
    da_pr = da_pr.sortby("lat")

    sub = da_pr.sel(lat=slice(LAT_MIN, LAT_MAX), lon=slice(LON_MIN, LON_MAX))
    cos_lat = np.cos(np.deg2rad(sub["lat"]))
    weights = cos_lat / cos_lat.sum()
    return (sub * 86400.0).weighted(weights).mean(dim=["lat", "lon"]).compute()


def extract_annual_rx5day(daily_1d: np.ndarray, n_years: int = N_YEARS) -> np.ndarray:
    """Computes 5-day rolling sum and extracts annual block maxima across n_years."""
    series = pd.Series(daily_1d.astype(np.float32))
    roll5 = series.rolling(window=5, min_periods=5).sum()

    n_days_total = len(roll5)
    days_per_yr = 360 if (n_days_total % 360 == 0 and n_days_total % 365 != 0) else 365

    annual_max = []
    for yr in range(n_years):
        start = yr * days_per_yr
        end = start + days_per_yr
        if end <= n_days_total:
            annual_max.append(roll5.iloc[start:end].max())
        elif start < n_days_total:
            annual_max.append(roll5.iloc[start:].max())

    return np.array(annual_max[:n_years], dtype=np.float32)


def download_file(url: str, output_path: str) -> None:
    """Downloads a NetCDF file via aria2c with a wget fallback."""
    if os.path.exists(output_path) and os.path.getsize(output_path) > 2048:
        return

    aria_cmd = [
        "aria2c", "-x", "16", "-s", "16", "-k", "1M",
        "--file-allocation=none", "--check-certificate=false",
        "--summary-interval=0", "--max-tries=5", "--retry-wait=5",
        "-o", os.path.basename(output_path),
        "-d", os.path.dirname(output_path) or ".",
        url,
    ]
    res = subprocess.run(aria_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if res.returncode != 0 or not os.path.exists(output_path) or os.path.getsize(output_path) < 2048:
        wget_cmd = ["wget", "--no-check-certificate", "-q", "-O", output_path, url]
        if subprocess.run(wget_cmd).returncode != 0:
            raise RuntimeError(f"Failed to download {url}")


def extract_ramp_up(col: intake.Catalog) -> pd.DataFrame:
    """Streams 1pctCO2 daily precipitation from Pangeo Zarr and extracts annual Rx5day."""
    rx5_up = {}
    time_coder = xr.coders.CFDatetimeCoder(use_cftime=True)
    max_days = N_YEARS * 365 + 100

    for model in MODELS:
        cache_csv = os.path.join(DATA_DIR, f"{model}_up_rx5day.csv")
        if os.path.exists(cache_csv):
            print(f"[UP] Loading cached {cache_csv}")
            rx5_up[model] = pd.read_csv(cache_csv, index_col=0)["rx5day"].values[:N_YEARS]
            continue

        print(f"[UP] Streaming {model} 1pctCO2 from Pangeo...")
        query = col.search(
            source_id=model, experiment_id="1pctCO2", variable_id="pr", table_id="day"
        )
        mapper = fsspec.get_mapper(query.df["zstore"].iloc[0], token="anon")
        with xr.open_zarr(mapper, consolidated=True, decode_times=time_coder) as ds:
            pr_slice = ds["pr"].isel(time=slice(0, min(ds.sizes["time"], max_days)))
            daily_eu = compute_eu_daily_pr(pr_slice).values
            ann_vals = extract_annual_rx5day(daily_eu, N_YEARS)

        pd.DataFrame({"rx5day": ann_vals}).to_csv(cache_csv)
        rx5_up[model] = ann_vals
        gc.collect()

    return pd.DataFrame(rx5_up)


def extract_ramp_down() -> pd.DataFrame:
    """Downloads 1pctCO2-cdr NetCDFs sequentially, computes 1D daily EU series, and extracts Rx5day."""
    rx5_down = {}
    time_coder = xr.coders.CFDatetimeCoder(use_cftime=True)

    for model in MODELS:
        cache_csv = os.path.join(DATA_DIR, f"{model}_down_rx5day.csv")
        if os.path.exists(cache_csv):
            print(f"[DOWN] Loading cached {cache_csv}")
            rx5_down[model] = pd.read_csv(cache_csv, index_col=0)["rx5day"].values[:N_YEARS]
            continue

        urls = HTTP_URLS_PR_DOWN[model]
        print(f"[DOWN] Downloading {model} CDR ({len(urls)} file(s))...")
        parts = []

        for idx, url in enumerate(urls, 1):
            temp_nc = os.path.join(DATA_DIR, f"tmp_rx5_{model}_{idx}.nc")
            try:
                download_file(url, temp_nc)
                with xr.open_dataset(temp_nc, decode_times=time_coder) as ds:
                    parts.append(compute_eu_daily_pr(ds["pr"]))
            finally:
                if os.path.exists(temp_nc):
                    os.remove(temp_nc)
                gc.collect()

        comb = xr.concat(parts, dim="time") if len(parts) > 1 else parts[0]
        ann_vals = extract_annual_rx5day(comb.values, N_YEARS)

        pd.DataFrame({"rx5day": ann_vals}).to_csv(cache_csv)
        rx5_down[model] = ann_vals
        del parts, comb
        gc.collect()

    return pd.DataFrame(rx5_down)


if __name__ == "__main__":
    catalog = intake.open_esm_datastore(PANGEO_CATALOG_URL)

    df_up = extract_ramp_up(catalog)
    df_up.to_csv(os.path.join(DATA_DIR, "ensemble_rx5day_up_140yr.csv"), index=False)

    df_down = extract_ramp_down()
    df_down.to_csv(os.path.join(DATA_DIR, "ensemble_rx5day_down_140yr.csv"), index=False)
    print("Rx5day extraction complete.")
