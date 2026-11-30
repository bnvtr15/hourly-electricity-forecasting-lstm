## 1. Introduction
Predicting the hourly electricity usage is important, because in doing so the grid operators have an idea of how much electricity is demanded every hour. This information will help them decide the amount of electricity is needed. Knowing the amount helps balance the supply, prevents causing blackout, and avoids wasting unnecessary energy. Because electricity usage changes continuously throughout the day, but usually follows a daily or weekly pattern, this causes it simple statistical models to have a hard time capturing the electricity usage pattern. So, one of the solutions is by using a Long Short-Term Memory (LSTM) network to learn past consumption behavior and forecast power demand one hour ahead.

## 2. Case Description
* Objective: To predict the amount of electricity demanded in next hour (t + 1) based on the historical data of the last 24 hours (t - 23 to t).
* Model Architecture:
  * Input Layer: 24 time steps with 1 feature (PJME_MW).
  * LSTM Layer 1: 64 units (return_sequences=True) followed by a Dropout(0.2) layer to prevent overfitting.
  * LSTM Layer 2: 32 units (return_sequences=False) followed by a Dropout(0.2) layer.
  * Dense Layers: A 16-unit ReLU hidden layer and a single linear output neuron predicting the next hour's power demand.
* Training Configuration: Compiled using the Adam optimizer and Mean Squared Error (MSE) loss function, trained over 12 epochs with a batch size of 64 and a 10% validation split.

## 3. Data Description
* Data source: PJM Hourly Energy Consumption Dataset (PJME_hourly.csv), available on https://www.kaggle.com/datasets/robikscube/hourly-energy-consumption.
* Features:
  * Datetime: Timestamp recorded at hourly intervals.
  * PJME_MW: Total regional electricity consumption measured in Megawatts (MW).
* Preprocessing Pipeline:
  * Malformed rows are skipped during ingestion (on_bad_lines='skip'), timestamps are parsed and sorted chronologically, and the most recent 10,000 hourly records are selected.
  * Values are scaled to the [0, 1] range using MinMaxScaler to stabilize gradient updates during training.
  * Data is transformed into sliding windows of 24 time steps (seq_length = 24) and split chronologically into 80% training (~7,980 sequences) and 20% testing (~1,996 sequences).

## 4. Performance Analysis
* Evaluation Metric: The model is evaluated on unseen test data using Mean Absolute Percentage Error (MAPE) and overall forecast accuracy (100 - MAPE) after inverse-transforming predictions back to Megawatts (MW).
* Quantitative Results: The model achieves approximately 97%–98% forecast accuracy (with a MAPE of roughly 2%–3%).
* Visual & Qualitative Findings: Across a 168-hour (1-week) test window, the predicted curve closely tracks actual electricity consumption. The LSTM successfully captures recurring 24-hour diurnal cycles, overnight demand troughs (~20,000–22,000 MW), and sharp peak loads exceeding 40,000 MW with minimal lag.

![Hourly Electricity Consumption Forecast](forecast_plot.png)

## 5. Coding
* Jupyter Notebook: [EnergyForecast.ipynb](./EnergyForecast.ipynb)
* Google Colab Link: (https://colab.research.google.com/drive/10X5MlX_5sX9uBg8vJRxhCvm3sA7OB1vQ?usp=sharing)
