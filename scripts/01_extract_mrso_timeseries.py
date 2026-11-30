"""Extract 140-year European area-weighted annual median soil moisture (mrso).

Streams GFDL-ESM4 (1pctCO2 and 1pctCO2-cdr) directly from Google Cloud Pangeo
Zarr and downloads CNRM-ESM2-1 NetCDF files sequentially via HTTP.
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
DATA_DIR = os.getenv("DATA_DIR", "./data/soil_moisture")
os.makedirs(DATA_DIR, exist_ok=True)

MODELS = ["CNRM-ESM2-1", "GFDL-ESM4"]
N_YEARS = 140
LAT_MIN, LAT_MAX = 35.0, 70.0
LON_MIN, LON_MAX = -15.0, 40.0

PANGEO_CATALOG_URL = "https://storage.googleapis.com/cmip6/pangeo-cmip6.json"

HTTP_URLS_MRSO = {
    "CNRM-ESM2-1": {
        "up": [
            "https://g-52ba3.fd635.8443.data.globus.org/css03_data/CMIP6/CMIP/CNRM-CERFACS/CNRM-ESM2-1/1pctCO2/r1i1p1f2/day/mrso/gr/v20181018/mrso_day_CNRM-ESM2-1_1pctCO2_r1i1p1f2_gr_18500101-19991231.nc"
        ],
        "down": [
            "https://g-52ba3.fd635.8443.data.globus.org/css03_data/CMIP6/CDRMIP/CNRM-CERFACS/CNRM-ESM2-1/1pctCO2-cdr/r1i1p1f2/day/mrso/gr/v20210121/mrso_day_CNRM-ESM2-1_1pctCO2-cdr_r1i1p1f2_gr_19900101-21891231.nc"
        ],
    }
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


def compute_europe_annual_median(ds: xr.Dataset) -> pd.Series:
    """Wraps longitude to [-180, 180], crops Europe, weights by cos(lat), and aggregates to annual medians."""
    if float(ds["lon"].max().values) > 180.0:
        ds = ds.assign_coords(lon=(((ds["lon"] + 180.0) % 360.0) - 180.0)).sortby("lon")
    ds = ds.sortby("lat")

    mrso_eu = ds["mrso"].sel(lat=slice(LAT_MIN, LAT_MAX), lon=slice(LON_MIN, LON_MAX))
    weights = np.cos(np.deg2rad(mrso_eu["lat"]))
    mrso_1d = mrso_eu.weighted(weights).mean(dim=["lat", "lon"]).compute().to_series()

    years = extract_years(ds["time"])
    df_temp = pd.DataFrame({"mrso": mrso_1d.values, "year": years})
    return df_temp.groupby("year")["mrso"].median().sort_index()


def download_file(url: str, output_path: str) -> None:
    """Downloads a NetCDF file via aria2c with a wget fallback."""
    aria_cmd = [
        "aria2c", "-x", "16", "-s", "16", "-k", "1M",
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


def extract_model_phase(
    col: intake.Catalog, model: str, experiment_id: str, phase_label: str
) -> np.ndarray:
    """Extracts 140-year annual median soil moisture via Pangeo Zarr or HTTP fallback."""
    cache_csv = os.path.join(DATA_DIR, f"{model}_{phase_label}_mrso.csv")
    if os.path.exists(cache_csv):
        print(f"[{phase_label.upper()}] Loading cached {cache_csv}")
        return pd.read_csv(cache_csv)["mrso"].values[:N_YEARS]

    time_coder = xr.coders.CFDatetimeCoder(use_cftime=True)
    query = col.search(
        experiment_id=experiment_id,
        source_id=model,
        variable_id="mrso",
        table_id="day",
    )

    if len(query.df) > 0:
        print(f"[{phase_label.upper()}] Streaming {model} from Pangeo...")
        mapper = fsspec.get_mapper(query.df["zstore"].iloc[0], token="anon")
        ds = xr.open_zarr(
            mapper, consolidated=True, decode_times=time_coder, chunks={"time": 365}
        )
        full_series = compute_europe_annual_median(ds).iloc[:N_YEARS]
        ds.close()
    else:
        urls = HTTP_URLS_MRSO[model][phase_label]
        print(f"[{phase_label.upper()}] Downloading {model} via HTTP ({len(urls)} file(s))...")
        series_list = []

        for idx, url in enumerate(urls, 1):
            temp_nc = os.path.join(DATA_DIR, f"temp_mrso_{model}_{phase_label}_{idx}.nc")
            try:
                download_file(url, temp_nc)
                ds = xr.open_dataset(
                    temp_nc, chunks={"time": 365}, decode_times=time_coder
                )
                series_list.append(compute_europe_annual_median(ds))
                ds.close()
            finally:
                if os.path.exists(temp_nc):
                    os.remove(temp_nc)
                gc.collect()

        full_series = pd.concat(series_list).sort_index()
        full_series = full_series[~full_series.index.duplicated(keep="first")].iloc[:N_YEARS]

    full_series.to_csv(cache_csv, index=True, header=["mrso"])
    gc.collect()
    return full_series.values


if __name__ == "__main__":
    catalog = intake.open_esm_datastore(PANGEO_CATALOG_URL)

    up_dict = {
        m: extract_model_phase(catalog, m, "1pctCO2", "up") for m in MODELS
    }
    down_dict = {
        m: extract_model_phase(catalog, m, "1pctCO2-cdr", "down") for m in MODELS
    }

    pd.DataFrame(up_dict).to_csv(
        os.path.join(DATA_DIR, "ensemble_mrso_up_140yr.csv"), index=False
    )
    pd.DataFrame(down_dict).to_csv(
        os.path.join(DATA_DIR, "ensemble_mrso_down_140yr.csv"), index=False
    )
    print("Soil moisture extraction complete.")
