# Hourly Electricity Consumption Forecasting using Stacked LSTM

## 1. Introduction
Accurate short-term electricity demand forecasting is essential for power grid operators to balance energy supply, prevent blackouts, and reduce operational waste. Because hourly electricity usage exhibits strong sequential dependencies—such as daily peak hours, overnight drops, and weekly cycles—traditional statistical models often struggle to capture non-linear temporal dynamics. This project implements a **Stacked Long Short-Term Memory (LSTM)** neural network to learn historical consumption patterns and forecast power demand one hour ahead.

## 2. Case Description
* **Objective:** Predict hourly electricity demand ($t + 1$) based on the preceding 24 hours of historical consumption ($t - 23$ to $t$).
* **Model Architecture:** A sequential deep learning pipeline consisting of:
  * **Input Layer:** 24 time steps with 1 feature (`PJME_MW`).
  * **LSTM Layer 1:** 64 units (`return_sequences=True`) followed by a `Dropout(0.2)` layer to prevent overfitting.
  * **LSTM Layer 2:** 32 units (`return_sequences=False`) followed by a `Dropout(0.2)` layer.
  * **Dense Layers:** A 16-unit `ReLU` hidden layer and a single linear output neuron predicting the next hour's power demand.
* **Training Configuration:** Compiled with the `Adam` optimizer and `Mean Squared Error (MSE)` loss function, trained over 12 epochs with a batch size of 64 and a 10% validation split.

## 3. Data Description
* **Source:** PJM Hourly Energy Consumption Dataset (`PJME_hourly.csv`), available on [Kaggle](https://www.kaggle.com/datasets/robikscube/hourly-energy-consumption).
* **Features:**
  * `Datetime`: Timestamp recorded at hourly intervals.
  * `PJME_MW`: Total regional electricity consumption measured in Megawatts (MW).
* **Preprocessing Pipeline:**
  1. Malformed rows are skipped during ingestion (`on_bad_lines='skip'`), timestamps are parsed and sorted chronologically, and the most recent **10,000 hourly records** are selected.
  2. Values are scaled to the $[0, 1]$ range using `MinMaxScaler` to stabilize gradient updates during training.
  3. Data is transformed into sliding windows of **24 time steps** (`seq_length = 24`) and split chronologically into **80% training** (~7,980 sequences) and **20% testing** (~1,996 sequences).

## 4. Performance Analysis
* **Evaluation Metric:** The model is evaluated on unseen test data using **Mean Absolute Percentage Error (MAPE)** and overall forecast accuracy ($100\% - \text{MAPE}$) after inverse-transforming predictions back to Megawatts (MW).
* **Quantitative Results:** The model achieves approximately **97%–98% forecast accuracy** (with a MAPE of roughly **2%–3%**).
* **Visual & Qualitative Findings:** Across a 168-hour (1-week) test window, the predicted curve closely tracks actual electricity consumption. The LSTM successfully captures recurring 24-hour diurnal cycles, overnight demand troughs (~20,000–22,000 MW), and sharp peak loads exceeding 40,000 MW with minimal lag.

![Hourly Electricity Consumption Forecast](forecast_plot.png)

## 5. Coding
* **Jupyter Notebook:** [`EnergyForecast.ipynb`](./EnergyForecast.ipynb)
* **Google Colab Link:** *(Tempel link Google Colab kamu yang sudah diset Anyone with the link)*
