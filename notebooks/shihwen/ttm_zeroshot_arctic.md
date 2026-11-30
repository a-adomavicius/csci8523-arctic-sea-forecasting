# Zero-Shot TinyTimeMixer (TTM) Evaluation: Key Findings & Conclusions

## 1. Experimental Overview
* **Model:** IBM Granite TinyTimeMixer (`ibm-granite/granite-timeseries-ttm-r2`, `512-48-ft-r2.1`), evaluated in a **zero-shot, channel-independent** setting (no Arctic fine-tuning; SST and SIC predicted separately).
* **Domain & Setup:** 1,579 area-weighted Arctic ocean grid cells (~100 km spacing across perennial ice, seasonal ice, and open water regimes) evaluated across 12 monthly start dates in 2025 (512-day context window, direct 1–48 day forecast horizon).
* **Baseline:** Persistence forecast (assuming future values remain identical to the last observed day).
* **Evaluation Metrics:** Area-weighted RMSE, MAE (equivalent to CRPS for deterministic point forecasts), and Forecast Skill Score ($\text{Skill} = 1 - \frac{\text{RMSE}_{\text{TTM}}}{\text{RMSE}_{\text{persistence}}}$).

---

## 2. Key Conclusions

### A. Short-Term (1-Day) Inertia vs. Medium-Term (7-Day) Trend Capture
* **1-Day Lead (`1d`):** Zero-shot TTM underperforms persistence across nearly all regimes and variables ($\text{Skill}$ ranging from $-0.07$ to $-0.12$), with the sole exception of SIC in open water ($+0.10$). Because ocean thermal inertia and ice cover change minimally over 24 hours, unadapted zero-shot predictions introduce slight fluctuations that perform worse than assuming no change.
* **7-Day Lead (`7d`):** As persistence errors accumulate over a week, TTM becomes competitive and outperforms the baseline in regimes with smooth, predictable trajectories—most notably in **open water**, achieving a skill score of **$+0.07$ for SST** ($0.6083^\circ\text{C}$ vs. $0.6572^\circ\text{C}$) and **$+0.34$ for SIC** ($0.0195$ vs. $0.0298$).

### B. Seasonal Ice Zone Remains the Primary Bottleneck
* While perennial ice (nearly constant ice cover) and open water (regular seasonal thermal cycles) yield relatively low errors, the **seasonal ice zone** exhibits the highest forecast uncertainty at a 7-day lead:
  * **SST RMSE:** $0.7808^\circ\text{C}$ ($\text{Skill} = -0.01$)
  * **SIC RMSE:** $0.1255$ ($\text{Skill} = +0.01$), with MAE ($0.0706$) lagging behind persistence ($0.0546$).
* Rapid phase transitions (melt onset and freeze-up) create sharp, non-linear jumps that a univariate zero-shot model struggles to anticipate.

### C. Seasonal & Spatial Error Dynamics
* **Strengths (Monotonic Trends & Marginal Ice Zones):** TTM excels during periods of steady, unidirectional change, such as **autumn ocean cooling (Sept–Nov)** for SST and **mid-summer rapid melt (July)** for SIC. Spatially, TTM beats persistence most consistently in the **Fram Strait, Barents Sea, and Norwegian/Greenland Seas**, where Atlantic inflow and ice-edge retreat follow coherent physical trends.
* **Weaknesses (Turning Points & Flat Plateaus):** 
  * *Turning Points:* At peak summer warmth (**August 15**), TTM over-extrapolates temperature trends, causing SST RMSE to spike to $\sim 1.75^\circ\text{C}$ (vs. $1.36^\circ\text{C}$ for persistence).
  * *Flat Plateaus:* During stable ice-free (**Aug–Sept**) or fully ice-covered periods, persistence achieves near-zero error, whereas TTM generates minor background noise.

### D. Architectural Limitation Motivates Multivariate Fine-Tuning
* Under zero-shot inference, TTM operates in a **channel-independent** mode—predicting SIC without observing rising SST, and predicting SST without observing ice retreat.
* This physical decoupling explains the delayed response during sudden melt events (e.g., Chukchi Sea showcase). Fine-tuning TTM with **channel-mixing** enabled on historical Arctic data is essential so the model can leverage cross-variable thermodynamic signals.

### E. High Computational Efficiency & Scalability
* Driven by its lightweight MLP-mixer architecture (~800k parameters) and direct multi-horizon output (predicting leads 1–48 in a single forward pass), zero-shot TTM achieved a throughput of **575 series/second on CPU** (completing 37,896 forecasts in 65.9 seconds).
* This efficiency makes scaling the benchmark to a multi-year evaluation period (**2021–2025**) and higher spatial resolutions highly feasible.

---

## 3. Recommended Next Steps
1. **Expand Benchmark Window:** Extend the evaluation from 2025 to the full **2021–2025** test period and include **14-day and 30-day** lead times to establish a complete multi-horizon baseline.
2. **Multivariate Fine-Tuning:** Train TTM on pre-2021 Arctic data with channel-mixing enabled (`SST` + `SIC`) to reduce phase-transition lag in seasonal ice zones.
3. **Cross-Model Comparison:** Benchmark both zero-shot and fine-tuned TTM against **Chronos-2** (using MAE/CRPS and RMSE) across identical regimes and lead times.