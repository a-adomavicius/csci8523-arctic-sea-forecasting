Arctic Sea Surface Temperature (SST) Forecasting

This repository contains the ongoing development for the CSCI 8523 project: building a time-series forecasting pipeline for Arctic Sea Surface Temperature (SST) using foundation models, specifically Hugging Face's PatchTSMixer (TTM).

🚀 Current Progress (What We Have Done)

Environment Setup: Successfully configured a customized MSI server environment (sst conda env) with Python 3.10, PyTorch, Transformers, and xarray.

Data Pipeline:

Loaded multi-year NOAA OISST NetCDF files (1982–2026) using xarray.open_mfdataset.

Reduced dimensionality by calculating the 1D Arctic regional mean SST.

Implemented strict chronological data splitting (70% Train, 10% Validation, 20% Test) to prevent data leakage.

PyTorch Integration: Built a custom PyTorch Dataset with a sliding window mechanism and DataLoader for batching.

Model Training: Successfully initialized the PatchTSMixerForPrediction model and executed a 5-epoch training loop.

Evaluation & Visualization: Verified model learning capacity (Validation Loss dropped to ~0.0040) and visualized a 7-day forecast on the unseen 2026 test set, successfully capturing the downward trend.

⚙️ Current Model Parameters

The current baseline model utilizes the following configuration:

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

Epochs: 5

📈 Identified Issues

Positive Offset (Bias): The current model predictions accurately capture the trend/slope of the test set but exhibit a constant positive offset. This is primarily because the time-series data is fed directly into the model without normalization, and the climate baseline has shifted between the training period (1980s-2010s) and the testing period (2026).

🗺️ Suggested Directions (Future Work)

To elevate this project for the Spatial and Temporal Data Mining course, we plan to pursue the following improvements:

Data Normalization (High Priority):

Implement Z-score standardization (e.g., using sklearn.preprocessing.StandardScaler) on the training set and apply it to the validation/test sets to eliminate the prediction offset.

Multivariate Forecasting:

Integrate Sea Ice Concentration (icec.day.mean.nc) as a second feature (num_input_channels=2). The latent heat dynamics between ice melt and SST will likely improve the model's anticipation of temperature drops.

Hyperparameter Tuning:

Increase context_length to 90 or 180 days to capture cross-seasonal trends.

Increase training epochs (e.g., 30-50) and implement Early Stopping to ensure complete convergence.

Spatiotemporal Modeling (Advanced):

Move away from the 1D global mean and retain the 2D (lat, lon) spatial grid.

Explore architectures that combine Convolutional Neural Networks (CNNs) for spatial feature extraction with Transformers for temporal modeling.

Baseline Benchmarking:

Implement an alternative forecasting model (e.g., Chronos-2) to compare performance, accuracy, and computational efficiency against TTM.