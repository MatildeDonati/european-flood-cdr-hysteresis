"""Extract 140-year European area-weighted annual median precipitation (pr).

Streams 1pctCO2 (ramp-up) from Google Cloud Pangeo Zarr and downloads
1pctCO2-cdr (ramp-down) NetCDF files sequentially in low-RAM time chunks.
"""

import gc
import os
import subprocess
import cftime
import fsspec
import intake
import numpy as np
import pandas as pd
import xarray as xr

# Configuration
DATA_DIR = os.getenv("DATA_DIR", "./data/precipitation")
os.makedirs(DATA_DIR, exist_ok=True)

MODELS = ["CESM2", "UKESM1-0-LL", "CanESM5", "GFDL-ESM4"]
N_YEARS = 140
TIME_CHUNK = 30
LAT_MIN, LAT_MAX = 35.0, 70.0
LON_MIN, LON_MAX = -15.0, 40.0

PANGEO_CATALOG_URL = "https://storage.googleapis.com/cmip6/pangeo-cmip6.json"

HTTP_URLS_DOWN = {
    "CanESM5": [
        "https://g-52ba3.fd635.8443.data.globus.org/css03_data/CMIP6/CDRMIP/CCCma/CanESM5/1pctCO2-cdr/r1i1p2f1/day/pr/gn/v20190429/pr_day_CanESM5_1pctCO2-cdr_r1i1p2f1_gn_19910101-21901231.nc"
    ],
    "GFDL-ESM4": [
        f"https://g-52ba3.fd635.8443.data.globus.org/css03_data/CMIP6/CDRMIP/NOAA-GFDL/GFDL-ESM4/1pctCO2-cdr/r1i1p1f1/day/pr/gr1/v20180701/pr_day_GFDL-ESM4_1pctCO2-cdr_r1i1p1f1_gr1_0{start}0101-0{start + 19}1231.nc"
        for start in range(141, 281, 20)
    ],
    "UKESM1-0-LL": [
        "https://esgf-node.ornl.gov/thredds/fileServer/css03_data/CMIP6/CDRMIP/MOHC/UKESM1-0-LL/1pctCO2-cdr/r1i1p1f2/day/pr/gn/v20200425/pr_day_UKESM1-0-LL_1pctCO2-cdr_r1i1p1f2_gn_19900101-20491230.nc",
        *[
            f"https://esgf-node.ornl.gov/thredds/fileServer/css03_data/CMIP6/CDRMIP/MOHC/UKESM1-0-LL/1pctCO2-cdr/r1i1p1f2/day/pr/gn/v20200425/pr_day_UKESM1-0-LL_1pctCO2-cdr_r1i1p1f2_gn_{start}0101-{start + 99}1230.nc"
            for start in range(2050, 2550, 100)
        ],
        "https://esgf-node.ornl.gov/thredds/fileServer/css03_data/CMIP6/CDRMIP/MOHC/UKESM1-0-LL/1pctCO2-cdr/r1i1p1f2/day/pr/gn/v20200425/pr_day_UKESM1-0-LL_1pctCO2-cdr_r1i1p1f2_gn_25500101-26391230.nc",
    ],
    "CESM2": [
        "https://esgf-data.ucar.edu/thredds/fileServer/esg_dataroot/CMIP6/CDRMIP/NCAR/CESM2/1pctCO2-cdr/r1i1p1f1/day/pr/gn/v20190613/pr_day_CESM2_1pctCO2-cdr_r1i1p1f1_gn_00010101-00101231.nc",
        "https://esgf-data.ucar.edu/thredds/fileServer/esg_dataroot/CMIP6/CDRMIP/NCAR/CESM2/1pctCO2-cdr/r1i1p1f1/day/pr/gn/v20190613/pr_day_CESM2_1pctCO2-cdr_r1i1p1f1_gn_00110101-00201231.nc",
        "https://esgf-data.ucar.edu/thredds/fileServer/esg_dataroot/CMIP6/CDRMIP/NCAR/CESM2/1pctCO2-cdr/r1i1p1f1/day/pr/gn/v20190613/pr_day_CESM2_1pctCO2-cdr_r1i1p1f1_gn_00210101-00301231.nc",
        "https://esgf-data.ucar.edu/thredds/fileServer/esg_dataroot/CMIP6/CDRMIP/NCAR/CESM2/1pctCO2-cdr/r1i1p1f1/day/pr/gn/v20190613/pr_day_CESM2_1pctCO2-cdr_r1i1p1f1_gn_00310101-00401231.nc",
        "https://esgf-data.ucar.edu/thredds/fileServer/esg_dataroot/CMIP6/CDRMIP/NCAR/CESM2/1pctCO2-cdr/r1i1p1f1/day/pr/gn/v20190613/pr_day_CESM2_1pctCO2-cdr_r1i1p1f1_gn_00410101-00491231.nc",
        *[
            f"https://esgf-data.ucar.edu/thredds/fileServer/esg_dataroot/CMIP6/CDRMIP/NCAR/CESM2/1pctCO2-cdr/r1i1p1f1/day/pr/gn/v20190613/pr_day_CESM2_1pctCO2-cdr_r1i1p1f1_gn_{start:04d}0101-{start + 9:04d}1231.nc"
            for start in range(50, 150, 10)
        ],
    ],
}


def extract_years(time_coord: xr.DataArray) -> np.ndarray:
    """Extracts integer calendar years safely across standard and cftime calendars."""
    time_vals = time_coord.values
    if hasattr(time_vals[0], "year"):
        return np.array([t.year for t in time_vals], dtype=np.int32)

    units = time_coord.attrs.get("units")
    calendar = time_coord.attrs.get("calendar", "standard")
    if units is None:
        raise ValueError("Missing time units attribute in dataset.")

    dates = cftime.num2date(
        time_vals, units=units, calendar=calendar, only_use_cftime_datetimes=True
    )
    return np.array([d.year for d in dates], dtype=np.int32)


def standardize_and_weight_europe(ds: xr.Dataset) -> xr.DataArray:
    """Wraps longitude to [-180, 180], crops Europe, converts to mm/day, and weights by cos(lat)."""
    if float(ds["lon"].max().values) > 180.0:
        ds = ds.assign_coords(lon=(((ds["lon"] + 180.0) % 360.0) - 180.0)).sortby("lon")
    ds = ds.sortby("lat")

    pr_eu = (ds["pr"] * 86400.0).sel(
        lat=slice(LAT_MIN, LAT_MAX), lon=slice(LON_MIN, LON_MAX)
    )
    weights = np.cos(np.deg2rad(pr_eu["lat"]))
    return pr_eu.weighted(weights).mean(dim=["lat", "lon"])


def fetch_ramp_up(col: intake.Catalog, models: list[str]) -> pd.DataFrame:
    """Streams 1pctCO2 daily precipitation from Pangeo and computes annual medians."""
    up_dict = {}
    for model in models:
        print(f"[Ramp-Up] Streaming {model} from Pangeo...")
        query = col.search(
            experiment_id="1pctCO2", source_id=model, variable_id="pr", table_id="day"
        )
        mapper = fsspec.get_mapper(query.df["zstore"].iloc[0], token="anon")
        ds = xr.open_zarr(mapper, consolidated=True, use_cftime=True)

        pr_weighted = standardize_and_weight_europe(ds)
        pr_series = pr_weighted.compute().to_series()
        years = extract_years(pr_weighted["time"])

        df_temp = pd.DataFrame({"pr": pr_series.values, "year": years})
        annual_median = df_temp.groupby("year")["pr"].median()
        up_dict[model] = annual_median.values[:N_YEARS]

    return pd.DataFrame(up_dict)


def process_netcdf_chunked(filepath: str) -> pd.Series:
    """Processes a local NetCDF file in low-RAM time chunks to compute annual medians."""
    ds = None
    try:
        ds = xr.open_dataset(
            filepath,
            engine="netcdf4",
            decode_times=False,
            chunks={"time": TIME_CHUNK},
            cache=False,
        )
        years = extract_years(ds["time"])
        pr_weighted = standardize_and_weight_europe(ds)
        n_time = pr_weighted.sizes["time"]

        yearly_values: dict[int, list[np.ndarray]] = {}
        for start in range(0, n_time, TIME_CHUNK):
            end = min(start + TIME_CHUNK, n_time)
            values = pr_weighted.isel(time=slice(start, end)).compute().values
            chunk_years = years[start:end]

            for yr in np.unique(chunk_years):
                yearly_values.setdefault(int(yr), []).append(values[chunk_years == yr])

            del values
            gc.collect()

        annual_medians = {
            yr: float(np.nanmedian(np.concatenate(pieces)))
            for yr, pieces in yearly_values.items()
        }
        return pd.Series(annual_medians, dtype=float).sort_index()
    finally:
        if ds is not None:
            ds.close()
        gc.collect()


def download_file(url: str, output_path: str) -> None:
    """Downloads a file using aria2c with a wget fallback."""
    aria_cmd = [
        "aria2c", "-x", "8", "-s", "8", "-k", "1M",
        "--file-allocation=none", "--summary-interval=0",
        "--max-tries=5", "--retry-wait=5",
        "-o", os.path.basename(output_path),
        "-d", os.path.dirname(output_path) or ".",
        url,
    ]
    if subprocess.run(aria_cmd).returncode != 0:
        wget_cmd = ["wget", "-q", "--show-progress", "-O", output_path, url]
        if subprocess.run(wget_cmd).returncode != 0:
            raise RuntimeError(f"Failed to download {url}")


def fetch_ramp_down(models: list[str]) -> pd.DataFrame:
    """Downloads and processes 1pctCO2-cdr NetCDF files sequentially with local caching."""
    down_dict = {}
    for model in models:
        cache_csv = os.path.join(DATA_DIR, f"{model}_pr_down.csv")
        if os.path.exists(cache_csv):
            print(f"[Ramp-Down] Loading cached {cache_csv}")
            down_dict[model] = pd.read_csv(cache_csv)["pr"].values[:N_YEARS]
            continue

        urls = HTTP_URLS_DOWN[model]
        print(f"[Ramp-Down] Processing {model} ({len(urls)} file(s))...")
        series_list = []

        for idx, url in enumerate(urls, 1):
            temp_nc = os.path.join(DATA_DIR, f"temp_{model}_{idx}.nc")
            try:
                download_file(url, temp_nc)
                series_list.append(process_netcdf_chunked(temp_nc))
            finally:
                if os.path.exists(temp_nc):
                    os.remove(temp_nc)
                gc.collect()

        full_series = pd.concat(series_list).sort_index()
        full_series = full_series[~full_series.index.duplicated(keep="first")].iloc[:N_YEARS]
        full_series.to_csv(cache_csv, index=True, header=["pr"])
        down_dict[model] = full_series.values

    return pd.DataFrame(down_dict)


if __name__ == "__main__":
    catalog = intake.open_esm_datastore(PANGEO_CATALOG_URL)
    df_up = fetch_ramp_up(catalog, MODELS)
    df_up.to_csv(os.path.join(DATA_DIR, "ensemble_pr_up_140yr.csv"), index=False)

    df_down = fetch_ramp_down(MODELS)
    df_down.to_csv(os.path.join(DATA_DIR, "ensemble_pr_down_140yr.csv"), index=False)
    print("Precipitation extraction complete.")
