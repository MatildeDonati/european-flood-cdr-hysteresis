"""Compute 2D grid-cell Liu et al. (2025) Hs and Rd maps for European soil moisture (mrso)."""

import gc
import os
import subprocess
import fsspec
import intake
import numpy as np
import xarray as xr

DATA_DIR = os.getenv("DATA_DIR", "./data/soil_moisture")
CACHE_NC_DIR = os.path.join(DATA_DIR, "cached_eu_nc")
OUT_DIR = os.getenv("OUT_DIR", "./results/liu_metrics")
os.makedirs(CACHE_NC_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

LAT_MIN, LAT_MAX = 35.0, 70.0
LON_MIN, LON_MAX = -15.0, 40.0
N_YEARS = 140
MODELS = ["CNRM-ESM2-1", "GFDL-ESM4"]

PANGEO_CATALOG_URL = "https://storage.googleapis.com/cmip6/pangeo-cmip6.json"

MRSO_DAY_URLS = {
    "CNRM-ESM2-1": {
        "ramp_up": "https://esgf-node.ornl.gov/thredds/fileServer/css03_data/CMIP6/CMIP/CNRM-CERFACS/CNRM-ESM2-1/1pctCO2/r1i1p1f2/day/mrso/gr/v20181018/mrso_day_CNRM-ESM2-1_1pctCO2_r1i1p1f2_gr_18500101-19991231.nc",
        "ramp_down": "https://esgf-node.ornl.gov/thredds/fileServer/css03_data/CMIP6/CDRMIP/CNRM-CERFACS/CNRM-ESM2-1/1pctCO2-cdr/r1i1p1f2/day/mrso/gr/v20210121/mrso_day_CNRM-ESM2-1_1pctCO2-cdr_r1i1p1f2_gr_19900101-21891231.nc",
    }
}


def preprocess_mrso(ds: xr.Dataset) -> xr.DataArray:
    """Normalizes longitude to [-180, 180] and crops to Europe lazily."""
    if float(ds["lon"].max().values) > 180.0:
        ds = ds.assign_coords(lon=(((ds["lon"] + 180.0) % 360.0) - 180.0)).sortby("lon")
    ds = ds.sortby("lat")
    return ds["mrso"].sel(lat=slice(LAT_MIN, LAT_MAX), lon=slice(LON_MIN, LON_MAX))


def fetch_cnrm_europe_annual(file_url: str, tmp_path: str, time_coder: xr.coders.CFDatetimeCoder) -> xr.DataArray:
    """Streams Europe via ORNL OPeNDAP first, falling back to full curl download."""
    opendap_url = file_url.replace("/thredds/fileServer/", "/thredds/dodsC/")
    try:
        print(f"  > Streaming European subset via OPeNDAP: {os.path.basename(file_url)}...")
        with xr.open_dataset(opendap_url, decode_times=time_coder) as ds:
            da_ann = (
                preprocess_mrso(ds)
                .groupby("time.year")
                .mean(dim="time")
                .isel(year=slice(0, N_YEARS))
                .compute()
            )
        return da_ann
    except Exception as exc:
        print(f"  ⚠ OPeNDAP unavailable ({exc}), falling back to full HTTP download...")

    for attempt in range(1, 5):
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        curl_cmd = [
            "curl", "-f", "-k", "-L", "-C", "-",
            "-A", "Mozilla/5.0", "--connect-timeout", "30",
            "--retry", "5", "--retry-delay", "5",
            "-o", tmp_path, file_url,
        ]
        subprocess.run(curl_cmd, check=False)
        try:
            with xr.open_dataset(
                tmp_path, engine="netcdf4", chunks={"time": 365}, decode_times=time_coder
            ) as ds:
                da_ann = (
                    preprocess_mrso(ds)
                    .groupby("time.year")
                    .mean(dim="time")
                    .isel(year=slice(0, N_YEARS))
                    .compute()
                )
            os.remove(tmp_path)
            return da_ann
        except Exception as read_err:
            print(f"  ⚠ Attempt {attempt} failed: {read_err}")

    raise RuntimeError(f"Could not download or open valid NetCDF from {file_url}")


def load_or_compute_2d_mrso() -> tuple[dict, dict]:
    """Loads cached 2D annual European mrso fields or extracts them from Pangeo/ORNL."""
    col = intake.open_esm_datastore(PANGEO_CATALOG_URL)
    time_coder = xr.coders.CFDatetimeCoder(use_cftime=True)
    mrso_up_2d, mrso_dn_2d = {}, {}

    for m in MODELS:
        cache_up = os.path.join(CACHE_NC_DIR, f"{m}_mrso_eu_ann_up.nc")
        cache_dn = os.path.join(CACHE_NC_DIR, f"{m}_mrso_eu_ann_dn.nc")

        # Ramp-Up
        if os.path.exists(cache_up):
            da_up = xr.open_dataarray(cache_up).load()
        elif m == "GFDL-ESM4":
            q = col.search(source_id=m, experiment_id="1pctCO2", table_id="day", variable_id="mrso")
            mapper = fsspec.get_mapper(q.df["zstore"].iloc[0], token="anon")
            with xr.open_zarr(mapper, consolidated=True, decode_times=time_coder) as ds:
                da_up = (
                    preprocess_mrso(ds)
                    .groupby("time.year")
                    .mean(dim="time")
                    .isel(year=slice(0, N_YEARS))
                    .compute()
                )
            da_up.assign_coords(year=np.arange(N_YEARS)).to_netcdf(cache_up)
        else:
            da_up = fetch_cnrm_europe_annual(
                MRSO_DAY_URLS[m]["ramp_up"],
                os.path.join(CACHE_NC_DIR, f"tmp_{m}_mrso_up.nc"),
                time_coder,
            )
            da_up.assign_coords(year=np.arange(N_YEARS)).to_netcdf(cache_up)

        # Ramp-Down
        if os.path.exists(cache_dn):
            da_dn = xr.open_dataarray(cache_dn).load()
        elif m == "GFDL-ESM4":
            q = col.search(source_id=m, experiment_id="1pctCO2-cdr", table_id="day", variable_id="mrso")
            mapper = fsspec.get_mapper(q.df["zstore"].iloc[0], token="anon")
            with xr.open_zarr(mapper, consolidated=True, decode_times=time_coder) as ds:
                da_dn = (
                    preprocess_mrso(ds)
                    .groupby("time.year")
                    .mean(dim="time")
                    .isel(year=slice(0, N_YEARS))
                    .compute()
                )
            da_dn.assign_coords(year=np.arange(N_YEARS)).to_netcdf(cache_dn)
        else:
            da_dn = fetch_cnrm_europe_annual(
                MRSO_DAY_URLS[m]["ramp_down"],
                os.path.join(CACHE_NC_DIR, f"tmp_{m}_mrso_dn.nc"),
                time_coder,
            )
            da_dn.assign_coords(year=np.arange(N_YEARS)).to_netcdf(cache_dn)

        mrso_up_2d[m] = da_up.assign_coords(year=np.arange(N_YEARS))
        mrso_dn_2d[m] = da_dn.assign_coords(year=np.arange(N_YEARS))
        gc.collect()

    # Regrid CNRM-ESM2-1 onto GFDL-ESM4 grid for Multi-Model Ensemble median
    target_lat = mrso_up_2d["GFDL-ESM4"].lat
    target_lon = mrso_up_2d["GFDL-ESM4"].lon

    cnrm_up_interp = mrso_up_2d["CNRM-ESM2-1"].interp(lat=target_lat, lon=target_lon).assign_coords(year=np.arange(N_YEARS))
    cnrm_dn_interp = mrso_dn_2d["CNRM-ESM2-1"].interp(lat=target_lat, lon=target_lon).assign_coords(year=np.arange(N_YEARS))

    mrso_up_2d["Multi-Model Ensemble"] = xr.concat(
        [cnrm_up_interp, mrso_up_2d["GFDL-ESM4"]], dim="model"
    ).median(dim="model")
    mrso_dn_2d["Multi-Model Ensemble"] = xr.concat(
        [cnrm_dn_interp, mrso_dn_2d["GFDL-ESM4"]], dim="model"
    ).median(dim="model")

    return mrso_up_2d, mrso_dn_2d


if __name__ == "__main__":
    mrso_up_2d, mrso_dn_2d = load_or_compute_2d_mrso()
    entities = ["CNRM-ESM2-1", "GFDL-ESM4", "Multi-Model Ensemble"]
    ds_out_vars = {}

    for ent in entities:
        da_up = mrso_up_2d[ent]
        da_dn = mrso_dn_2d[ent]

        base_2d = da_up.isel(year=slice(0, 30)).mean(dim="year")
        peak_2d = da_up.isel(year=slice(110, 140)).mean(dim="year")
        rest_2d = da_dn.isel(year=slice(110, 140)).mean(dim="year")

        delta_2d = peak_2d - base_2d
        denom_2d = np.abs(delta_2d).where(np.abs(delta_2d) > 1e-2, np.nan)
        delta_safe = delta_2d.where(np.abs(delta_2d) > 1e-2, np.nan)

        da_dn_aligned = da_dn.isel(year=slice(None, None, -1)).assign_coords(year=da_up.year)

        safe_key = ent.replace("-", "_").replace(" ", "_")
        ds_out_vars[f"{safe_key}_Hs"] = (da_dn_aligned - da_up).mean(dim="year") / denom_2d
        ds_out_vars[f"{safe_key}_Rd"] = 1.0 - ((rest_2d - base_2d) / delta_safe)

    out_nc = os.path.join(OUT_DIR, "mrso_spatial_hs_rd.nc")
    xr.Dataset(ds_out_vars).to_netcdf(out_nc)
    print(f"Saved 2D spatial Hs and Rd grids to '{out_nc}'.")
