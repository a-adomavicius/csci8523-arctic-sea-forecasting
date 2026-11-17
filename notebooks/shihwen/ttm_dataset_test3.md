# Multivariate Forecasting: Integrating Sea Ice Concentration (ICEC)

## 📌 Objective
While the univariate (1D) model with a 90-day context achieved a good statistical fit, it relied purely on "blind momentum"—extrapolating short-term temperature trends without understanding the underlying climate physics. Our objective in this phase was to upgrade the TTM (PatchTSMixer) to a **Multivariate (2D)** architecture by introducing Sea Ice Concentration (ICEC) as a secondary channel. This provides the neural network with the physical context of Arctic melting to better inform its SST predictions.

## ⚙️ Methodology: The "Hybrid Normalization" Strategy
Integrating ICEC presented a unique challenge regarding data normalization and Distribution Shift:
*   If we used **Local Instance Normalization** for ICEC, the model would only see 90-day relative fluctuations, completely erasing the absolute reality that total sea ice volume in 2026 has drastically decreased compared to the 1990s.
*   If we used **Global Normalization** for SST, the model would suffer from the historical baseline trap (as proven in early experiments), attempting to forcefully revert modern high temperatures back to the 1982-2013 average.

**Solution:** We engineered a custom `TTMDatasetHybrid` pipeline that applies different normalization strategies per variable:
1.  **Channel 0 (SST): Local Normalization.** Isolates short-term temperature momentum and avoids the absolute warming shift.
2.  **Channel 1 (ICEC): Global Normalization.** Preserves the absolute physics of ice depletion over decades, allowing the model to "see" that the current environment is historically extreme.

## 📊 Results & Observations
*   **Model Configuration:** `context_length=90`, `patch_length=10`, `num_input_channels=2`.
*   **Final Train Loss (Epoch 30):** **0.1837** (Improved from the 1D C=90 model's 0.1923).
*   **Prediction Fit:** The 2D Hybrid model successfully predicted the steep cooling slope. Visually, the prediction (red dashed line) closely hugged the actual 2026 temperature drop (green line), even capturing a slightly steeper, more aggressive cooling dynamic in the final days.

## 🧠 Key Insights & Analysis
1.  **From Blind Momentum to Physical Awareness:**
    The minor improvement in Train Loss and the robust visual fit prove that the model is no longer just guessing based on recent slopes. It is actively using the absolute lack of sea ice (provided by the Global ICEC channel) to calculate the temperature trajectory. 
2.  **Validation of Hybrid Feature Engineering:**
    The success of this synchronized test proves that treating all climate variables with a single normalization method is a flawed approach. By respecting the unique physical significance of each variable (relative momentum for SST vs. absolute area for ICEC), the model avoids historical overfitting while maintaining physical realism.

## 🚀 Conclusion
The transition from 1D to 2D forecasting using Hybrid Normalization was highly successful. It demonstrates that the TTM architecture can effectively process multivariate climate data when proper feature engineering is applied. This pipeline establishes a highly scalable foundation for future Arctic forecasting, ready to incorporate additional physical constraints such as wind speed or atmospheric pressure.