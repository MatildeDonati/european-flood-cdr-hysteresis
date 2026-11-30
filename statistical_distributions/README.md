# Pixelwise Statistical Distribution Analysis (Europe, CMIP6 CDRMIP)

This module evaluates full probability density functions (PDFs), cumulative distribution functions (CDFs), and distribution moments (**Mean**, **Median**, **Skewness**, and **Excess Kurtosis**) across Europe ($35^\circ\text{–}70^\circ\text{N}$, $15^\circ\text{W–}40^\circ\text{E}$) across three 30-year climate windows:

1. **Baseline (`1pctCO2`, Years 1–30):** Pre-industrial reference ($\sim 285\text{ ppm }\text{CO}_2$).
2. **Peak $\text{CO}_2$ (`1pctCO2`, Years 111–140):** Quadrupled $\text{CO}_2$ peak ($\sim 1145\text{ ppm }\text{CO}_2$).
3. **Restored CDR (`1pctCO2-cdr`, Years 111–140 / Combined Years 251–280):** Post-removal return to $\sim 285\text{ ppm }\text{CO}_2$.

## Methodology
- **Pixel-First Aggregation:** Moments, Gaussian KDE PDFs (`scott` bandwidth) / empirical histograms, and ECDFs are computed independently at every valid grid cell before performing $\cos(\text{lat})$ area-weighted spatial averaging across Europe.
- **Multi-Model Ensemble:** Computed as the equal-weighted average across participating CMIP6 models for each variable.

## Scripts / Notebooks
| File | Variable | Models Included | Estimator |
| :--- | :--- | :--- | :--- |
| `01_daily_precipitation_pr` | Daily Precipitation (`pr`, mm/day) | CESM2, UKESM1-0-LL, CanESM5, GFDL-ESM4 | Gaussian KDE + ECDF |
| `02_soil_moisture_mrso` | Total Soil Moisture (`mrso`, $\text{kg/m}^2$) | CNRM-ESM2-1, GFDL-ESM4 | Gaussian KDE + ECDF |
| `03_total_runoff_mrro` | Daily Total Runoff (`mrro`, mm/day) | CanESM5, GFDL-ESM4, CNRM-ESM2-1, NorESM2-LM | Empirical Histogram + ECDF |
| `04_surface_temperature_tas` | Daily Near-Surface Air Temperature (`tas`, °C) | CanESM5, MIROC-ES2L, ACCESS-ESM1-5, GFDL-ESM4, CNRM-ESM2-1, NorESM2-LM, UKESM1-0-LL | Gaussian KDE + ECDF |
| `05_extreme_precip_rx5day` | Annual Max 5-Day Precipitation (`Rx5day`, mm) | CESM2, UKESM1-0-LL, CanESM5, GFDL-ESM4 | Gaussian KDE + ECDF |
