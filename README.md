# Hysteresis and Irreversibility of European Floods under Carbon Dioxide Removal

> **Master's Thesis Repository**  
> Investigating whether European hydroclimatic flood drivers and socio-economic flood damages recover symmetrically when atmospheric $\text{CO}_2$ is drawn back down to pre-industrial levels, or whether ocean thermal inertia, atmospheric circulation shifts, and antecedent catchment memory induce irreversible flood hysteresis.

---

## 1. Scientific Motivation & Physical Background

Anthropogenic $\text{CO}_2$ emissions are the primary driver of global warming and hydrological cycle intensification. Under Paris Agreement overshoot pathways, large-scale **Carbon Dioxide Removal (CDR)** is evaluated as a primary strategy to return global temperatures below $1.5\text{–}2\,^\circ\text{C}$. However, the Earth system does not respond symmetrically to emissions and removal: deep ocean heat inertia, delayed Atlantic Meridional Overturning Circulation (AMOC) recovery, and land-surface storage lags cause climate variables to follow path-dependent **hysteresis** trajectories.

In Europe, river floods are governed by the compound interaction of three primary physical mechanisms:
1. **Antecedent Soil Moisture Excess:** Dominates flood generation across Western, Central, and Southeastern Europe.
2. **Snowmelt:** Governs seasonal flood peaks across Northeastern Europe and Scandinavia.
3. **Extreme Precipitation:** Acts as the primary standalone trigger mainly in steep, high-relief mountain belts (Alps, Carpathians, Pyrenees).

By combining idealized CMIP6 overshoot simulations with extreme precipitation indices, quantitative hysteresis/reversibility diagnostics, historical impact records, and non-linear statistical emulation, this thesis evaluates both the **physical reversibility of European flood drivers** and the **socio-economic reversibility of flood damages**.

---

## 2. Experimental Framework & Data

### Climate Simulations (CMIP6 CDRMIP)
This study analyzes the **CDR-Reversibility** protocol from the Carbon Dioxide Removal Model Intercomparison Project (CDRMIP; Keller et al., 2018) across the European domain ($35^\circ\text{–}70^\circ\text{N}$, $15^\circ\text{W–}40^\circ\text{E}$):
* **Ramp-Up (`1pctCO2`, 140 years):** Atmospheric $\text{CO}_2$ increases at $1\%\text{ yr}^{-1}$ from pre-industrial levels ($\sim 284.7\text{ ppm}$) until quadrupling ($4\times\text{CO}_2$, $\sim 1145\text{ ppm}$).
* **Ramp-Down (`1pctCO2-cdr`, 140 years):** Branched from $4\times\text{CO}_2$, atmospheric $\text{CO}_2$ is removed at $1\%\text{ yr}^{-1}$ until returning to $\sim 284.7\text{ ppm}$.

### Hydroclimatic Variables & Extreme Indices
| Variable / Index | Description | Units | Role in Flood Analysis |
| :--- | :--- | :--- | :--- |
| **`pr`** | Daily Precipitation | $\text{mm day}^{-1}$ | Atmospheric moisture supply |
| **`Rx5day`** | Annual Maximum Consecutive 5-Day Precipitation | $\text{mm}$ | Multi-day synoptic deluge extreme |
| **`mrro`** | Daily Total Runoff | $\text{mm day}^{-1}$ | Integrated surface + subsurface liquid water surplus |
| **`mrso`** | Total Column Soil Moisture | $\text{kg m}^{-2}$ | Catchment saturation & antecedent memory |
| **`tas`** | Daily Near-Surface Air Temperature | $^\circ\text{C}$ | Thermal proxy for snowmelt timing & evaporative demand |

**Participating CMIP6 Earth System Models:** `CanESM5`, `CNRM-ESM2-1`, `GFDL-ESM4`, `UKESM1-0-LL`, `CESM2`, `NorESM2-LM`, `MIROC-ES2L`, and `ACCESS-ESM1-5` (subset per variable based on daily CDRMIP archive completeness).

---

## 3. Thesis Workflow

1. **Physical Interpretation:** Establish the mechanistic framework linking climate overshoot and CDR to hysteresis and irreversibility in European flood drivers and downstream flood damages.
2. **CMIP6 Data Extraction:** Extract daily fields of precipitation (`pr`), total runoff (`mrro`), soil moisture (`mrso`), and near-surface air temperature (`tas`) from the CMIP6 `1pctCO2` and `1pctCO2-cdr` experiments across the European domain.
3. **Distribution & Reversibility Analysis of Core Flood Drivers:** Quantify climate hysteresis and reversibility, evaluate probability density functions (PDFs) and cumulative distribution functions (CDFs), and perform two-sample **Kolmogorov–Smirnov (K–S)** statistical difference tests for `pr`, `mrro`, `mrso`, and `tas` across each individual model and the multi-model ensemble.
4. **Extreme Precipitation Index Calculation:** Compute the literature-based **Maximum Consecutive 5-Day Precipitation (`Rx5day`)** index from daily precipitation fields across the 280-year transient cycle.
5. **Distribution & Reversibility Analysis of `Rx5day`:** Quantify hysteresis and reversibility, derive PDFs and CDFs, and conduct two-sample **K–S tests** for `Rx5day` across each participating model and the multi-model ensemble.
6. **Quantitative Hysteresis & Reversibility Metrics:** Apply the normalized hysteresis ($H_s$) and reversibility degree ($R_d$) metrics from [Liu et al. (2025)](https://www.nature.com/articles/s44221-025-00487-8) to both single hydroclimatic variables and the `Rx5day` extreme index.
7. **Metric Synthesis & European Hotspot Identification:** Compare the Liu et al. ($H_s$, $R_d$) metrics against K–S test results across flood drivers to identify spatial hotspots of irreversible hydrological change across Europe.
8. **Historical Flood Impact Dataset Identification:** Compile and harmonize multi-decadal historical European flood impact records (such as inundated area, direct economic loss, or displaced population) at the river-basin or regional scale.
9. **Non-Linear Flood Damage Emulation & Projection:** Formulate and train a non-linear climate statistical emulator linking historical flood damages and inundated areas to `Rx5day` and hydroclimatic predictors to project future flood damages and evaluate socio-economic hysteresis and reversibility across the transient $\text{CO}_2$ ramp-up and CDR ramp-down simulations.

---

## 4. Getting Started

### Installation
```bash
git clone [https://github.com/](https://github.com/)<your-username>/european-flood-cdr-hysteresis.git
cd european-flood-cdr-hysteresis
pip install -r statistical_distributions/requirements.txt
