# Execution Pipeline (`scripts/`)

This directory contains the end-to-end processing, statistical testing, hysteresis quantification, and visualisation scripts for the European CMIP6 CDRMIP analysis (`1pctCO2` ramp-up vs. `1pctCO2-cdr` ramp-down across $35^\circ\text{–}70^\circ\text{N}$, $15^\circ\text{W–}40^\circ\text{E}$).

---

## Pipeline Overview

The scripts are numbered sequentially (`01` through `05`) to reflect data dependencies:

```text
[01_extract_*_timeseries.py] ──► Annual European area-weighted time series (.csv)
              │
              ├──► [02_plot_*_trajectories.py] ──► CO₂-phase hysteresis loop figures (.png)
              ├──► [03_run_ks_test.py] ──────────► Two-sample Kolmogorov–Smirnov tables (.csv)
              └──► [04_compute_liu_metrics.py] ──► Hysteresis (Hs) & Reversibility (Rd) metrics (.csv)
                                                               │
                                                               ▼
                                             [05_plot_synthesis_heatmap.py] ──► Multi-model Hs/Rd synthesis figure (.png)
