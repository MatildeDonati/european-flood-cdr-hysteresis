"""Extract 140-year European area-weighted annual median total runoff (mrro).

Streams available datasets (GFDL-ESM4) from Google Cloud Pangeo Zarr and
downloads missing 1pctCO2 and 1pctCO2-cdr NetCDF files sequentially in
low-RAM time chunks.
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
DATA_DIR = os.getenv("DATA_DIR", "./data/runoff")
os.makedirs(DATA_DIR, exist_ok=True)

MODELS = ["CanESM5", "CNRM-ESM2-1", "GFDL-ESM4", "NorESM2-LM"]
N_YEARS = 140
TIME_CHUNK = 30
LAT_MIN, LAT_MAX = 35.0, 70.0
LON_MIN, LON_MAX = -15.0, 40.0

PANGEO_CATALOG_URL = "https://storage.googleapis.com/cmip6/pangeo-cmip6.json"

HTTP_URLS_UP = {
    "CanESM5": [
        "https://esgf-node.ornl.gov/thredds/fileServer/css03_data/CMIP6/CMIP/CCCma/CanESM5/1pctCO2/r2i1p2f1/day/mrro/gn/v20190429/mrro_day_CanESM5_1pctCO2_r2i1p2f1_gn_18500101-20001231.nc"
    ],
    "CNRM-ESM2-1": [
        "https://esgf-node.ornl.gov/thredds/fileServer/css03_data/CMIP6/CMIP/CNRM-CERFACS/CNRM-ESM2-1/1pctCO2/r1i1p1f2/day/mrro/gr/v20181018/mrro_day_CNRM-ESM2-1_1pctCO2_r1i1p1f2_gr_18500101-19991231.nc"
    ],
    "NorESM2-LM": [
        f"https://g-52ba3.fd635.8443.data.globus.org/css03_data/CMIP6/CMIP/NCC/NorESM2-LM/1pctCO2/r1i1p1f1/day/mrro/gn/v20190815/mrro_day_NorESM2-LM_1pctCO2_r1i1p1f1_gn_{start:04d}0101-{start + 9:04d}1231.nc"
        for start in range(1, 141, 10)
    ],
}

HTTP_URLS_DOWN = {
    "CanESM5": [
        "https://esgf-node.ornl.gov/thredds/fileServer/css03_data/CMIP6/CDRMIP/CCCma/CanESM5/1pctCO2-cdr/r1i1p2f1/day/mrro/gn/v20190429/mrro_day_CanESM5_1pctCO2-cdr_r1i1p2f1_gn_19910101-21901231.nc"
    ],
    "CNRM-ESM2-1": [
        "https://g-52ba3.fd635.8443.data.globus.org/css03_data/CMIP6/CDRMIP/CNRM-CERFACS/CNRM-ESM2-1/1pctCO2-cdr/r1i1p1f2/day/mrro/gr/v20210121/mrro_day_CNRM-ESM2-1_1pctCO2-cdr_r1i1p1f2_gr_19900101-21891231.nc"
    ],
    "GFDL-ESM4": [
        f"https://esgf-node.ornl.gov/thredds/fileServer/css03_data/CMIP6/CDRMIP/NOAA-GFDL/GFDL-ESM4/1pctCO2-cdr/r1i1p1f1/day/mrro/gr1/v20180701/mrro_day_GFDL-ESM4_1pctCO2-cdr_r1i1p1f1_gr1_0{start}0101-0{start + 19}1231.nc"
        for start in range(141, 281, 20)
    ],
    "NorESM2-LM": [
        "https://g-52ba3.fd635.8443.data.globus.org/css03_data/CMIP6/CDRMIP/NCC/NorESM2-LM/1pctCO2-cdr/r1i1p1f1/day/mrro/gn/v20210118/mrro_day_NorESM2-LM_1pctCO2-cdr_r1i1p1f1_gn_01410101-01491231.nc",
        *[
            f"https://g-52ba3.fd635.8443.data.globus.org/css03_data/CMIP6/CDRMIP/NCC/NorESM2-LM/1pctCO2-cdr/r1i1p1f1/day/mrro/gn/v20210118/mrro_day_NorESM2-LM_1pctCO2-cdr_r1i1p1f1_gn_{start:04d}0101-{start + 9:04d}1231.nc"
            for start in range(150, 280, 10)
        ],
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


def standardize_and_weight_europe(ds: xr.Dataset) -> xr.DataArray:
    """Wraps longitude to [-180, 180], crops Europe, converts to mm/day, and weights by cos(lat)."""
    if float(ds["lon"].max().values) > 180.0:
        ds = ds.assign_coords(lon=(((ds["lon"] + 180.0) % 360.0) - 180.0)).sortby("lon")
    ds = ds.sortby("lat")

    mrro_eu = (ds["mrro"] * 86400.0).sel(
        lat=slice(LAT_MIN, LAT_MAX), lon=slice(LON_MIN, LON_MAX)
    )
    weights = np.cos(np.deg2rad(mrro_eu["lat"]))
    return mrro_eu.weighted(weights).mean(dim=["lat", "lon"])


def process_netcdf_chunked(filepath: str) -> pd.Series:
    """Processes a local NetCDF file in low-RAM time chunks to compute true annual medians."""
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
        mrro_weighted = standardize_and_weight_europe(ds)
        n_time = mrro_weighted.sizes["time"]

        yearly_values: dict[int, list[np.ndarray]] = {}
        for start in range(0, n_time, TIME_CHUNK):
            end = min(start + TIME_CHUNK, n_time)
            values = np.asarray(
                mrro_weighted.isel(time=slice(start, end)).compute().values,
                dtype=np.float64,
            )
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
    """Downloads a file via aria2c (16 connections) with a wget fallback."""
    aria_cmd = [
        "aria2c", "-x", "16", "-s", "16", "-k", "1M",
        "--file-allocation=none", "--summary-interval=0",
        "--check-certificate=false", "--max-tries=5", "--retry-wait=5",
        "-o", os.path.basename(output_path),
        "-d", os.path.dirname(output_path) or ".",
        url,
    ]
    if subprocess.run(aria_cmd).returncode != 0:
        wget_cmd = [
            "wget", "-q", "--no-check-certificate", "--tries=3",
            "--timeout=60", "-O", output_path, url,
        ]
        if subprocess.run(wget_cmd).returncode != 0:
            raise RuntimeError(f"Failed to download {url}")


def extract_experiment_mrro(
    col: intake.Catalog,
    experiment_id: str,
    phase_label: str,
    http_registry: dict[str, list[str]],
) -> pd.DataFrame:
    """Extracts 140-year annual median runoff using Pangeo Zarr first, then HTTP fallback."""
    results = {}
    for model in MODELS:
        cache_csv = os.path.join(DATA_DIR, f"{model}_mrro_{phase_label}.csv")
        if os.path.exists(cache_csv):
            print(f"[{phase_label.upper()}] Loading cached {cache_csv}")
            results[model] = pd.read_csv(cache_csv)["mrro"].values[:N_YEARS]
            continue

        query = col.search(
            experiment_id=experiment_id,
            source_id=model,
            variable_id="mrro",
            table_id="day",
        )

        if len(query.df) > 0:
            print(f"[{phase_label.upper()}] Streaming {model} from Pangeo...")
            mapper = fsspec.get_mapper(query.df["zstore"].iloc[0], token="anon")
            ds = xr.open_zarr(mapper, consolidated=True, use_cftime=True)

            mrro_weighted = standardize_and_weight_europe(ds)
            mrro_series = mrro_weighted.compute().to_series()
            years = extract_years(mrro_weighted["time"])

            df_temp = pd.DataFrame({"mrro": mrro_series.values, "year": years})
            full_series = df_temp.groupby("year")["mrro"].median().sort_index().iloc[:N_YEARS]
            ds.close()
        else:
            urls = http_registry.get(model, [])
            print(f"[{phase_label.upper()}] Downloading {model} via HTTP ({len(urls)} file(s))...")
            series_list = []

            for idx, url in enumerate(urls, 1):
                temp_nc = os.path.join(DATA_DIR, f"temp_{model}_{phase_label}_{idx}.nc")
                try:
                    download_file(url, temp_nc)
                    series_list.append(process_netcdf_chunked(temp_nc))
                finally:
                    if os.path.exists(temp_nc):
                        os.remove(temp_nc)
                    gc.collect()

            full_series = pd.concat(series_list).sort_index()
            full_series = full_series[~full_series.index.duplicated(keep="first")].iloc[:N_YEARS]

        full_series.to_csv(cache_csv, index=True, header=["mrro"])
        results[model] = full_series.values
        gc.collect()

    return pd.DataFrame(results)


if __name__ == "__main__":
    catalog = intake.open_esm_datastore(PANGEO_CATALOG_URL)

    df_up = extract_experiment_mrro(catalog, "1pctCO2", "up", HTTP_URLS_UP)
    df_up.to_csv(os.path.join(DATA_DIR, "ensemble_mrro_up_140yr.csv"), index=False)

    df_down = extract_experiment_mrro(catalog, "1pctCO2-cdr", "down", HTTP_URLS_DOWN)
    df_down.to_csv(os.path.join(DATA_DIR, "ensemble_mrro_down_140yr.csv"), index=False)
    print("Total runoff extraction complete.")
