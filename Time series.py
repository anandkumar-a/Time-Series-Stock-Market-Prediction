import yfinance as yf
import pandas as pd

# Step 2: Data Collection
def download_stock_data(ticker='AAPL', start='2015-01-01', end='2024-12-31'):
    df = yf.download(ticker, start=start, end=end)
    df.to_csv(f"{ticker}_stock_data.csv")
    return df

# Example:
df = download_stock_data()
print(df.head())



# Step 3: Data Preprocessing
df = df[['Open', 'High', 'Low', 'Close', 'Volume']].dropna()
df = df.asfreq('B')  # Business days frequency
df = df.fillna(method='ffill')  # Forward fill
print(df.info())


import matplotlib.pyplot as plt
import seaborn as sns

# Step 4: EDA
plt.figure(figsize=(12, 6))
df['Close'].plot(title='Stock Closing Price Over Time')
plt.show()

# Distribution plot
sns.histplot(df['Close'], kde=True)
plt.title("Close Price Distribution")
plt.show()


#Forcasting Model
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_squared_error

# Train-test split
train = df['Close'][:-200]
test = df['Close'][-200:]

# Fit ARIMA model
model_arima = ARIMA(train, order=(5,1,0))
model_arima_fit = model_arima.fit()
forecast_arima = model_arima_fit.forecast(steps=200)

plt.plot(test.index, test, label='Actual')
plt.plot(test.index, forecast_arima, label='ARIMA Forecast')
plt.legend()
plt.title("ARIMA Forecast vs Actual")
plt.show()

# Fit SARIMA model
from statsmodels.tsa.statespace.sarimax import SARIMAX

# Train-test split (same as used earlier)
train = df['Close'][:-200]
test = df['Close'][-200:]

# SARIMA Model
model_sarima = SARIMAX(train, order=(2,1,2), seasonal_order=(1,1,1,12))
model_sarima_fit = model_sarima.fit()

# Forecast
forecast_sarima = model_sarima_fit.forecast(steps=200)

"""from statsmodels.tsa.statespace.sarimax import SARIMAX

model_sarima = SARIMAX(train, order=(2,1,2), seasonal_order=(1,1,1,12))
model_sarima_fit = model_sarima.fit()
forecast_sarima = model_sarima_fit.forecast(steps=200)

plt.plot(test.index, test, label='Actual')
plt.plot(test.index, forecast_sarima, label='SARIMA Forecast')
plt.legend()
plt.title("SARIMA Forecast vs Actual")
plt.show()"""

# Fit prophet model
from prophet import Prophet

df_prophet = df.reset_index()[['Date', 'Close']]
df_prophet.columns = ['ds', 'y']

model_prophet = Prophet()
model_prophet.fit(df_prophet)

future = model_prophet.make_future_dataframe(periods=150)
forecast = model_prophet.predict(future)

model_prophet.plot(forecast)
plt.title("Prophet Forecast")
plt.show()


# Fit LSTM Model
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
import numpy as np

# Scale data
scaler = MinMaxScaler()
scaled_close = scaler.fit_transform(df[['Close']])

# Sequence generation
def create_dataset(data, time_step=60):
    X, y = [], []
    for i in range(len(data) - time_step - 1):
        X.append(data[i:(i + time_step), 0])
        y.append(data[i + time_step, 0])
    return np.array(X), np.array(y)

X, y = create_dataset(scaled_close)
X = X.reshape(X.shape[0], X.shape[1], 1)

# LSTM model
model_lstm = Sequential([
    LSTM(50, return_sequences=True, input_shape=(60, 1)),
    LSTM(50),
    Dense(1)
])

model_lstm.compile(optimizer='adam', loss='mse')
model_lstm.fit(X, y, epochs=10, batch_size=64, verbose=1)

# Evaluation model
from sklearn.metrics import mean_absolute_error, mean_squared_error

def evaluate_model(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    print(f"MAE: {mae:.2f}")
    print(f"MSE: {mse:.2f}")

evaluate_model(test, forecast_arima)
evaluate_model(test, forecast_sarima)



