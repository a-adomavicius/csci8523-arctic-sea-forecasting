🚀 Current Progress

Environment Setup: Successfully configured a customized MSI server environment (sst conda env) with Python 3.10, PyTorch, Transformers, and xarray.

Data Pipeline:

Loaded multi-year NOAA OISST NetCDF files (1982–2026) using xarray.open_mfdataset.

Reduced dimensionality by calculating the 1D Arctic regional mean SST.

Implemented strict chronological data splitting (70% Train, 10% Validation, 20% Test) to prevent data leakage.

Advanced Preprocessing (New):

Discovered that traditional global standardization (scikit-learn StandardScaler) fails due to the non-stationary nature of Arctic climate data (distribution shift between historical training data and recent testing data).

Successfully implemented Local Instance Normalization within a custom PyTorch Dataset. Each 30-day context window is dynamically scaled using its own mean and standard deviation, effectively aligning the baseline for extreme recent years (e.g., 2026).

Model Training & Evaluation: Executed a 10-epoch training loop. Visualized the predictions with an inverse transform, proving that Local Instance Normalization significantly reduces the positive offset/bias while perfectly capturing the downward temperature trend.

⚙️ Current Model Parameters

Data Split

Total Span: 1982 - 2026

Train Set: 70% (~1982 to 2013)

Validation Set: 10% (~2013 to 2017)

Test Set: 20% (~2017 to 2026)

TTM (PatchTSMixer) Configuration

num_input_channels: 1 (1D Arctic mean SST)

context_length: 30 (Days of historical data passed to the model)

prediction_length: 7 (Days to forecast into the future)

patch_length: 5 (Time series is divided into patches of 5 days)

Training Hyperparameters

Batch Size: 32

Optimizer: AdamW

Learning Rate: 1e-3 (0.001)

Loss Function: Mean Squared Error (MSELoss)

Epochs: 10 (Increased from 5)

Normalization: Local Instance Normalization (Dynamic per-window scaling)

📈 Key Findings & Improvements

Resolved Positive Offset: The initial model exhibited a persistent positive bias when predicting 2026 data based on 1980s-2010s training weights. By applying Local Instance Normalization, the starting point of the predicted 7-day forecast was successfully pulled down to closely match the actual values, cutting the error margin by more than half.

🗺️ Suggested Directions (Next Steps)

To elevate this project for the Spatial and Temporal Data Mining course, we plan to pursue the following improvements:

Hyperparameter Tuning (Immediate):

Increase training epochs from 10 to 30-50. A slight gap remains between the predicted and actual lines; giving the model more iterations to converge its Prediction Head weights will likely close this gap entirely.

Increase context_length to 90 or 180 days to capture cross-seasonal trends.

Multivariate Forecasting:

Integrate Sea Ice Concentration (icec.day.mean.nc) as a second feature (num_input_channels=2). The latent heat dynamics between ice melt and SST will provide critical physical context for the model.

Spatiotemporal Modeling (Advanced):

Move away from the 1D global mean and retain the 2D (lat, lon) spatial grid.

Explore architectures that combine Convolutional Neural Networks (CNNs) for spatial feature extraction with Transformers for temporal modeling.

Baseline Benchmarking:

Implement an alternative forecasting model (e.g., Chronos-2) to compare performance, accuracy, and computational efficiency against TTM.