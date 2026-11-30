import os
import subprocess
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
from scipy import stats

LAT_MIN, LAT_MAX = 35.0, 70.0
LON_MIN, LON_MAX = -15.0, 40.0


def get_cache_dir(subfolder_name):
    """Uses Google Drive when running in Colab, otherwise falls back to a local cache directory."""
    try:
        from google.colab import drive
        drive.mount('/content/drive')
        cache_dir = f'/content/drive/MyDrive/{subfolder_name}'
    except ImportError:
        cache_dir = os.path.join('./data_cache', subfolder_name)
    os.makedirs(cache_dir, exist_ok=True)
    return cache_dir


def crop_europe(ds_or_da):
    """Wraps longitude to [-180, 180] and crops to Europe (35-70N, -15-40E)."""
    if float(ds_or_da.lon.max()) > 180.0:
        ds_or_da = ds_or_da.assign_coords(lon=(((ds_or_da.lon + 180.0) % 360.0) - 180.0)).sortby('lon')
    lat_slice = slice(LAT_MIN, LAT_MAX) if ds_or_da.lat[0] < ds_or_da.lat[-1] else slice(LAT_MAX, LAT_MIN)
    return ds_or_da.sel(lat=lat_slice, lon=slice(LON_MIN, LON_MAX))


def safe_download(url, filename):
    """Downloads a temporary NetCDF file using aria2c with wget fallback."""
    if os.path.exists(filename):
        os.remove(filename)
    cmd = ["aria2c", "-x", "8", "-s", "8", "-k", "1M", "--file-allocation=none", "--summary-interval=0", "-o", filename, url]
    res = subprocess.run(cmd)
    if res.returncode != 0 or not os.path.exists(filename) or os.path.getsize(filename) < 1024:
        subprocess.run(["wget", "-q", "-O", filename, url])
    return os.path.exists(filename) and os.path.getsize(filename) >= 1024


def slice_30yr_era_by_year(da_eu, start_offset_yr, end_offset_yr):
    """Slices an exact 30-year window by model calendar year (handles 360_day, noleap, standard)."""
    years = np.array([t.year for t in da_eu.time.values])
    unique_yrs = np.unique(years)
    target_yrs = set(unique_yrs[start_offset_yr:end_offset_yr])
    return da_eu.isel(time=np.isin(years, list(target_yrs)))


def compute_pixelwise_kde_dist(data_3d, lats, x_grid):
    """
    Computes Mean, Median, Skewness, Kurtosis, Gaussian KDE PDF, and ECDF pixel-by-pixel
    over valid European cells, followed by cosine-of-latitude spatial aggregation.
    """
    n_time, n_lat, n_lon = data_3d.shape
    dx = x_grid[1] - x_grid[0]
    lat_weights = np.cos(np.deg2rad(lats))[:, None]
    weights_2d = np.broadcast_to(lat_weights, (n_lat, n_lon))

    pix_mean   = np.nanmean(data_3d, axis=0)
    pix_median = np.nanmedian(data_3d, axis=0)
    pix_std    = np.nanstd(data_3d, axis=0)

    valid_cells = np.isfinite(pix_mean)
    valid_var   = valid_cells & (pix_std > 1e-6)

    pix_skew = np.full((n_lat, n_lon), np.nan, dtype=np.float64)
    pix_kurt = np.full((n_lat, n_lon), np.nan, dtype=np.float64)

    agg_pdf = np.zeros_like(x_grid, dtype=np.float64)
    agg_cdf = np.zeros_like(x_grid, dtype=np.float64)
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
            ecdf = np.searchsorted(np.sort(ts), x_grid, side='right') / len(ts)
            agg_cdf += w_i * ecdf

            if np.std(ts, ddof=1) > 1e-6:
                kde = stats.gaussian_kde(ts, bw_method='scott')
                pdf_vals = kde(x_grid)
            else:
                pdf_vals = np.zeros_like(x_grid)
                idx0 = np.argmin(np.abs(x_grid - np.mean(ts)))
                pdf_vals[idx0] = 1.0 / dx
            agg_pdf += w_i * pdf_vals

    m_mask = np.isfinite(pix_mean)
    d_mask = np.isfinite(pix_median)
    s_mask = np.isfinite(pix_skew)
    k_mask = np.isfinite(pix_kurt)

    return {
        'Mean':     float(np.sum(pix_mean[m_mask]   * weights_2d[m_mask])   / np.sum(weights_2d[m_mask])),
        'Median':   float(np.sum(pix_median[d_mask] * weights_2d[d_mask]) / np.sum(weights_2d[d_mask])),
        'Skewness': float(np.sum(pix_skew[s_mask]   * weights_2d[s_mask])   / np.sum(weights_2d[s_mask])),
        'Kurtosis': float(np.sum(pix_kurt[k_mask]   * weights_2d[k_mask])   / np.sum(weights_2d[k_mask])),
        'PDF':      agg_pdf / w_sum_dist,
        'CDF':      agg_cdf / w_sum_dist
    }


def plot_pdf_cdf_panel(entity_name, res_dict, x_pdf, x_cdf, xlabel, xlim, med_fmt=".2f", legend_loc_pdf="upper right"):
    """Generates standardized dual-panel PDF and CDF comparison plots across Baseline, Peak, and CDR eras."""
    fig, (ax_pdf, ax_cdf) = plt.subplots(1, 2, figsize=(14, 5.2), dpi=150)

    styles = {
        'Baseline': {'label': 'Baseline (Yrs 1–30, ~285 ppm)',       'color': '#111111', 'ls': '-',  'lw': 2.2},
        'Peak':     {'label': 'Peak CO₂ (Yrs 111–140, ~1145 ppm)',   'color': '#D62728', 'ls': '-',  'lw': 2.2},
        'CDR':      {'label': 'Restored CDR (Yrs 251–280, ~285 ppm)','color': '#1F77B4', 'ls': '--', 'lw': 2.2},
    }

    for era, st in styles.items():
        pdf_y = res_dict[era]['PDF']
        cdf_y = res_dict[era]['CDF']
        med_x = res_dict[era]['Median']

        ax_pdf.plot(x_pdf, pdf_y, color=st['color'], linestyle=st['ls'], linewidth=st['lw'],
                    label=f"{st['label']} (Med={med_x:{med_fmt}})")
        ax_pdf.axvline(med_x, color=st['color'], linestyle=':', linewidth=1.2, alpha=0.8)
        ax_cdf.plot(x_cdf, cdf_y, color=st['color'], linestyle=st['ls'], linewidth=st['lw'], label=st['label'])

    ax_pdf.set_title(f"{entity_name} — PDF", fontsize=12, fontweight='bold')
    ax_pdf.set_xlabel(xlabel, fontsize=11)
    ax_pdf.set_ylabel("Probability Density", fontsize=11)
    ax_pdf.set_xlim(*xlim)
    ax_pdf.set_ylim(bottom=0)
    ax_pdf.grid(True, linestyle='--', alpha=0.35)
    ax_pdf.legend(loc=legend_loc_pdf, fontsize=9, frameon=True)

    ax_cdf.set_title(f"{entity_name} — CDF", fontsize=12, fontweight='bold')
    ax_cdf.set_xlabel(xlabel, fontsize=11)
    ax_cdf.set_ylabel("Cumulative Probability F(x)", fontsize=11)
    ax_cdf.set_xlim(*xlim)
    ax_cdf.set_ylim(0, 1.02)
    ax_cdf.grid(True, linestyle='--', alpha=0.35)
    ax_cdf.legend(loc='lower right', fontsize=9, frameon=True)

    plt.tight_layout()
    plt.show()
