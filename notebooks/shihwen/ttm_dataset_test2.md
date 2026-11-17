# Ablation Study: Impact of Context Length on 1D SST Forecasting

## 📌 Objective

To investigate how the length of historical input (`context_length`) affects the prediction accuracy of the TTM (PatchTSMixer) model when forecasting Arctic Sea Surface Temperature (SST). We tested three different context windows to see if "more historical data" leads to better future predictions.

## ⚙️ Experimental Setup

* **Model:** PatchTSMixer (1D Input: SST)

* **Training Data:** 1982 – 2013 (Historical Climate)

* **Test Data:** 2017 – 2026 (Recent Climate with extreme warming)

* **Configurations Tested:**

  1. `context_length=30`, `patch_length=5` (Short-term)

  2. `context_length=90`, `patch_length=10` (Quarterly)

  3. `context_length=180`, `patch_length=15` (Half-year)

## 📊 Results & Observations

*Note: Results were evaluated using chronologically synchronized future predictions (the exact same 7-day target window in 2026).*

| Configuration | Final Train Loss (Epoch 30) | Prediction Fit (Visual vs. Actual) | 
| ----- | ----- | ----- | 
| **C=30, P=5** | 0.7291 | **Underestimates Drop.** Vision is too narrow, missing the broader seasonal momentum. | 
| **C=90, P=10** | 0.1923 | **Best Fit.** Perfectly tracks the actual cooling slope. The "Goldilocks" zone. | 
| **C=180, P=15** | **0.0536** | **Worst Fit.** Fails to cool down; significantly overestimates actual SST. | 

**The Paradox of Overfitting:** The model with the *lowest* training loss (C=180) performed the *worst* on the 2026 test data, highlighting a severe disconnect between historical memorization and future generalization.

## 🧠 Key Insights & Analysis

This result highlights a classic intersection of **Overfitting**, **Climate Distribution Shift**, and the **Goldilocks Effect**:

1. **The "Historical Baggage" of Long Contexts (C=180):**
   With a train loss of only 0.0536, this model perfectly memorized the 1982-2013 training data. When it observes a full 180-day seasonal wave in 2026, it retrieves seasonal patterns learned from the 1990s. However, the Arctic climate has fundamentally changed. The model applies outdated cooling logic to a 2026 environment, resulting in a failure to predict the steep modern temperature drop. It is heavily overfitted to the past.

2. **The "Short-Sighted" Limitation (C=30):**
   Providing only 30 days of context forces the model to ignore long-term history, which prevents historical overfitting. However, 30 days is *too* short. The model cannot grasp the macro "seasonal momentum" required to sustain a continuous temperature drop, causing its prediction to flatten out prematurely.

3. **The "Goldilocks" Sweet Spot (C=90):**
   A 90-day context provides the perfect balance. It gives the model enough contextual momentum to understand that a major seasonal shift is occurring, but it is short enough to prevent the model from triggering deeply ingrained, half-year historical biases. This "moderate ignorance" acts as a powerful regularization tool, allowing it to generalize beautifully to the unseen 2026 climate.

## 🚀 Conclusion & Next Steps

For a **univariate (1D)** SST forecasting model, extending the historical context to 180 days is actively detrimental due to climate distribution shifts and historical overfitting. The optimal baseline configuration is a quarterly context (`context_length=90`), which balances seasonal momentum with local adaptability.

To successfully utilize longer historical contexts and understand the physics behind *why* the seasonal cooling patterns are changing, the model must be upgraded to a **Multivariate (2D)** architecture. The next step is to incorporate **Sea Ice Concentration (ICEC)** using Hybrid Normalization, allowing the neural network to ground its temperature predictions in the absolute reality of vanishing ice.