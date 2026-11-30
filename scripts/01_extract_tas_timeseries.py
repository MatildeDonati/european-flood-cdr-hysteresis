"""Extract 140-year European area-weighted annual median temperature (tas).

Streams available 1pctCO2 runs from Google Cloud Pangeo Zarr and downloads
missing ramp-up (MIROC-ES2L) and all 1pctCO2-cdr NetCDF files sequentially in
low-RAM time chunks, converting Kelvin to degrees Celsius.
"""

import gc
import os
import subprocess
import urllib.request
import cftime
import fsspec
import intake
import numpy as np
import pandas as pd
import xarray as xr

# Configuration
DATA_DIR = os.getenv("DATA_DIR", "./data/temperature")
os.makedirs(DATA_DIR, exist_ok=True)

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
TIME_CHUNK = 3650  # 10 years per low-RAM block
LAT_MIN, LAT_MAX = 35.0, 70.0
LON_MIN, LON_MAX = -15.0, 40.0

PANGEO_CATALOG_URL = "https://storage.googleapis.com/cmip6/pangeo-cmip6.json"


def build_miroc_ramp_up_urls(start_yr: int = 1850, n_years: int = N_YEARS) -> list[str]:
    """Probes active ESGF directories and generates annual HTTP URLs for MIROC-ES2L 1pctCO2."""
    mirrors = [
        "https://esgf-node.ornl.gov/thredds/fileServer/css03_data/CMIP6/CMIP/MIROC/MIROC-ES2L/1pctCO2/r1i1p1f2/day/tas/gn",
        "https://g-52ba3.fd635.8443.data.globus.org/css03_data/CMIP6/CMIP/MIROC/MIROC-ES2L/1pctCO2/r1i1p1f2/day/tas/gn",
    ]
    versions = ["v20190823", "v20200318", "v20191129", "v20210317"]
    test_file = f"tas_day_MIROC-ES2L_1pctCO2_r1i1p1f2_gn_{start_yr}0101-{start_yr}1231.nc"

    active_base = None
    for mirror in mirrors:
        for ver in versions:
            candidate = f"{mirror}/{ver}/{test_file}"
            try:
                req = urllib.request.Request(candidate, method="HEAD")
                with urllib.request.urlopen(req, timeout=8) as resp:
                    if resp.status == 200:
                        active_base = f"{mirror}/{ver}"
                        break
            except Exception:
                continue
        if active_base:
            break

    if not active_base:
        active_base = f"{mirrors[0]}/v20190823"

    return [
        f"{active_base}/tas_day_MIROC-ES2L_1pctCO2_r1i1p1f2_gn_{yr}0101-{yr}1231.nc"
        for yr in range(start_yr, start_yr + n_years)
    ]


HTTP_URLS_UP = {
    "MIROC-ES2L": build_miroc_ramp_up_urls(start_yr=1850, n_years=N_YEARS),
}

HTTP_URLS_DOWN = {
    "ACCESS-ESM1-5": [
        "https://esgf-node.ornl.gov/thredds/fileServer/css03_data/CMIP6/CDRMIP/CSIRO/ACCESS-ESM1-5/1pctCO2-cdr/r1i1p1f1/day/tas/gn/v20191214/tas_day_ACCESS-ESM1-5_1pctCO2-cdr_r1i1p1f1_gn_02410101-02901231.nc",
        "https://esgf-node.ornl.gov/thredds/fileServer/css03_data/CMIP6/CDRMIP/CSIRO/ACCESS-ESM1-5/1pctCO2-cdr/r1i1p1f1/day/tas/gn/v20191214/tas_day_ACCESS-ESM1-5_1pctCO2-cdr_r1i1p1f1_gn_02910101-03401231.nc",
        "https://esgf-node.ornl.gov/thredds/fileServer/css03_data/CMIP6/CDRMIP/CSIRO/ACCESS-ESM1-5/1pctCO2-cdr/r1i1p1f1/day/tas/gn/v20191214/tas_day_ACCESS-ESM1-5_1pctCO2-cdr_r1i1p1f1_gn_03410101-03801231.nc",
    ],
    "CNRM-ESM2-1": [
        "https://esgf-node.ornl.gov/thredds/fileServer/css03_data/CMIP6/CDRMIP/CNRM-CERFACS/CNRM-ESM2-1/1pctCO2-cdr/r1i1p1f2/day/tas/gr/v20210121/tas_day_CNRM-ESM2-1_1pctCO2-cdr_r1i1p1f2_gr_19900101-21891231.nc",
    ],
    "CanESM5": [
        "https://esgf-node.ornl.gov/thredds/fileServer/css03_data/CMIP6/CDRMIP/CCCma/CanESM5/1pctCO2-cdr/r1i1p2f1/day/tas/gn/v20190429/tas_day_CanESM5_1pctCO2-cdr_r1i1p2f1_gn_19910101-21901231.nc",
    ],
    "GFDL-ESM4": [
        f"https://esgf-node.ornl.gov/thredds/fileServer/css03_data/CMIP6/CDRMIP/NOAA-GFDL/GFDL-ESM4/1pctCO2-cdr/r1i1p1f1/day/tas/gr1/v20180701/tas_day_GFDL-ESM4_1pctCO2-cdr_r1i1p1f1_gr1_0{start}0101-0{start + 19}1231.nc"
        for start in range(141, 281, 20)
    ],
    "NorESM2-LM": [
        "https://esgf-node.ornl.gov/thredds/fileServer/css03_data/CMIP6/CDRMIP/NCC/NorESM2-LM/1pctCO2-cdr/r1i1p1f1/day/tas/gn/v20210118/tas_day_NorESM2-LM_1pctCO2-cdr_r1i1p1f1_gn_01410101-01491231.nc",
        *[
            f"https://esgf-node.ornl.gov/thredds/fileServer/css03_data/CMIP6/CDRMIP/NCC/NorESM2-LM/1pctCO2-cdr/r1i1p1f1/day/tas/gn/v20210118/tas_day_NorESM2-LM_1pctCO2-cdr_r1i1p1f1_gn_{start:04d}0101-{start + 9:04d}1231.nc"
            for start in range(150, 280, 10)
        ],
    ],
    "UKESM1-0-LL": [
        "https://esgf-node.ornl.gov/thredds/fileServer/css03_data/CMIP6/CDRMIP/MOHC/UKESM1-0-LL/1pctCO2-cdr/r1i1p1f2/day/tas/gn/v20200425/tas_day_UKESM1-0-LL_1pctCO2-cdr_r1i1p1f2_gn_19900101-20491230.nc",
        "https://esgf-node.ornl.gov/thredds/fileServer/css03_data/CMIP6/CDRMIP/MOHC/UKESM1-0-LL/1pctCO2-cdr/r1i1p1f2/day/tas/gn/v20200425/tas_day_UKESM1-0-LL_1pctCO2-cdr_r1i1p1f2_gn_20500101-21491230.nc",
    ],
    "MIROC-ES2L": [
        f"https://esgf-node.ornl.gov/thredds/fileServer/css03_data/CMIP6/CDRMIP/MIROC/MIROC-ES2L/1pctCO2-cdr/r1i1p1f2/day/tas/gn/v20220506/tas_day_MIROC-ES2L_1pctCO2-cdr_r1i1p1f2_gn_{yr}0101-{yr}1231.nc"
        for yr in range(1989, 1989 + N_YEARS)
    ],
}


def extract_years(time_coord: xr.DataArray) -> np.ndarray:
    """Extracts integer calendar years safely across standard and cftime calendars."""
    time_vals = time_coord.values
    if hasattr(time_vals[0], "year"):
        return np.array([t.year for t in time_vals], dtype=np.int32)

    units = time_coord.attrs.get("units", time_coord.encoding.get("units"))
    calendar = time_coord.attrs.get(
        "calendar", time_coord.encoding.get("calendar", "standard")
    )
    if units is None:
        raise ValueError("Missing time units attribute in dataset.")

    dates = cftime.num2date(
        time_vals, units=units, calendar=calendar, only_use_cftime_datetimes=True
    )
    return np.array([d.year for d in dates], dtype=np.int32)


def compute_europe_annual_median_tas(ds: xr.Dataset) -> pd.Series:
    """Standardizes coordinates, converts K to °C, area-weights Europe, and returns annual medians."""
    if float(ds["lon"].max().values) > 180.0:
        ds = ds.assign_coords(lon=(((ds["lon"] + 180.0) % 360.0) - 180.0)).sortby("lon")
    ds = ds.sortby("lat")

    # Truncate multi-century files to first ~145 years (53,000 days) before loading
    if ds.sizes.get("time", 0) > 53000:
        ds = ds.isel(time=slice(0, 53000))

    tas_eu = ds["tas"].sel(lat=slice(LAT_MIN, LAT_MAX), lon=slice(LON_MIN, LON_MAX))
    weights = np.cos(np.deg2rad(tas_eu["lat"]))
    total_days = tas_eu.sizes["time"]

    daily_vals = []
    daily_years = []
    for start in range(0, total_days, TIME_CHUNK):
        block = tas_eu.isel(time=slice(start, start + TIME_CHUNK)) - 273.15
        w_mean = block.weighted(weights).mean(dim=["lat", "lon"]).compute()
        daily_vals.append(w_mean.values)
        daily_years.append(extract_years(w_mean["time"]))
        del block, w_mean
        gc.collect()

    df_daily = pd.DataFrame({
        "tas": np.concatenate(daily_vals),
        "year": np.concatenate(daily_years),
    })
    return df_daily.groupby("year")["tas"].median().sort_index()


def download_file(url: str, output_path: str) -> None:
    """Downloads a NetCDF file via aria2c with a wget fallback."""
    aria_cmd = [
        "aria2c", "-x", "16", "-s", "16", "-k", "1M",
        "--file-allocation=none", "--check-certificate=false",
        "--summary-interval=0", "--max-tries=5", "--retry-wait=5",
        "-o", os.path.basename(output_path),
        "-d", os.path.dirname(output_path) or ".",
        url,
    ]
    res = subprocess.run(aria_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if res.returncode != 0 or not os.path.exists(output_path) or os.path.getsize(output_path) < 1024:
        wget_cmd = ["wget", "--no-check-certificate", "-q", "-O", output_path, url]
        if subprocess.run(wget_cmd).returncode != 0:
            raise RuntimeError(f"Failed to download {url}")


def extract_experiment_tas(
    col: intake.Catalog,
    experiment_id: str,
    phase_label: str,
    http_registry: dict[str, list[str]],
) -> pd.DataFrame:
    """Extracts 140-year annual median temperature via Pangeo Zarr or HTTP fallback."""
    results = {}
    time_coder = xr.coders.CFDatetimeCoder(use_cftime=True)

    for model in MODELS:
        cache_csv = os.path.join(DATA_DIR, f"{model}_tas_day_{phase_label}.csv")
        if os.path.exists(cache_csv):
            print(f"[{phase_label.upper()}] Loading cached {cache_csv}")
            results[model] = pd.read_csv(cache_csv)["tas"].values[:N_YEARS]
            continue

        if model in http_registry:
            urls = http_registry[model]
            print(f"[{phase_label.upper()}] Downloading {model} via HTTP ({len(urls)} file(s))...")
            series_list = []
            collected_years = 0

            for idx, url in enumerate(urls, 1):
                temp_nc = os.path.join(DATA_DIR, f"temp_{model}_{phase_label}_{idx}.nc")
                try:
                    download_file(url, temp_nc)
                    with xr.open_dataset(
                        temp_nc, decode_times=time_coder, chunks={"time": 365}
                    ) as ds:
                        ann_med = compute_europe_annual_median_tas(ds)
                        series_list.append(ann_med)
                        collected_years += len(ann_med)
                finally:
                    if os.path.exists(temp_nc):
                        os.remove(temp_nc)
                    gc.collect()

                if collected_years >= N_YEARS:
                    break

            full_series = pd.concat(series_list).sort_index()
            full_series = full_series[~full_series.index.duplicated(keep="first")].iloc[:N_YEARS]
        else:
            print(f"[{phase_label.upper()}] Streaming {model} from Pangeo...")
            query = col.search(
                experiment_id=experiment_id,
                source_id=model,
                variable_id="tas",
                table_id="day",
            )
            mapper = fsspec.get_mapper(query.df["zstore"].iloc[0], token="anon")
            ds = xr.open_zarr(
                mapper, consolidated=True, decode_times=time_coder, chunks={"time": 365}
            )
            full_series = compute_europe_annual_median_tas(ds).iloc[:N_YEARS]
            ds.close()

        full_series.to_csv(cache_csv, header=["tas"], index=False)
        results[model] = full_series.values
        gc.collect()

    return pd.DataFrame(results)


if __name__ == "__main__":
    catalog = intake.open_esm_datastore(PANGEO_CATALOG_URL)

    df_up = extract_experiment_tas(catalog, "1pctCO2", "up", HTTP_URLS_UP)
    df_up.to_csv(os.path.join(DATA_DIR, "ensemble_tas_up_140yr.csv"), index=False)

    df_down = extract_experiment_tas(catalog, "1pctCO2-cdr", "down", HTTP_URLS_DOWN)
    df_down.to_csv(os.path.join(DATA_DIR, "ensemble_tas_down_140yr.csv"), index=False)
    print("Temperature extraction complete.")
