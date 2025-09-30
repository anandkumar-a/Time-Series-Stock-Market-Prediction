import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf


#LOAD FILES
# Change this to your actual file path
file_path = "D:\Zidio Internship\Stock Dataset.xlsx"

# Load all sheets into a dictionary
sheets_dict = pd.read_excel(file_path, sheet_name=None)

# Check available sheet names (symbols)
print(sheets_dict.keys())

#PREPROCESSING

df = sheets_dict['AAPL']

# Make sure Date column is datetime
df['Date'] = pd.to_datetime(df['Date'])
df.set_index('Date', inplace=True)

# Check
print(df.head())
# Basic Plot
plt.figure(figsize=(12, 6))
plt.plot(df['Close'], label='Close Price')
plt.title('AAPL Close Price Over Time')
plt.xlabel('Date')
plt.ylabel('Price')
plt.grid()
plt.legend()
plt.show()


#EDA
print(df.shape)
print(df.info())
print(df.isnull().sum())
print(df.describe())
plt.figure(figsize=(14,6))
plt.plot(df['Close'], label='Close Price')
plt.title("Closing Price over Time")
plt.xlabel("Date")
plt.ylabel("Price")
plt.legend()
plt.show()


df['MA20'] = df['Close'].rolling(window=20).mean()
df['MA50'] = df['Close'].rolling(window=50).mean()

plt.figure(figsize=(14,6))
plt.plot(df['Close'], label='Close Price')
plt.plot(df['MA20'], label='20-Day MA', color='orange')
plt.plot(df['MA50'], label='50-Day MA', color='green')
plt.title("Moving Averages")
plt.xlabel("Date")
plt.ylabel("Price")
plt.legend()
plt.show()

df['Daily Return'] = df['Close'].pct_change()

plt.figure(figsize=(10,5))
sns.histplot(df['Daily Return'].dropna(), bins=50, kde=True)
plt.title("Distribution of Daily Returns")
plt.xlabel("Daily Return")
plt.ylabel("Frequency")
plt.show()

plt.figure(figsize=(8,6))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm')
plt.title("Correlation Heatmap")
plt.show()

df['Volatility'] = df['Close'].rolling(window=20).std()

plt.figure(figsize=(14,6))
plt.plot(df['Volatility'], label='20-Day Rolling Volatility')
plt.title("Volatility over Time")
plt.xlabel("Date")
plt.ylabel("Volatility")
plt.legend()
plt.show()

plot_acf(df['Close'].dropna(), lags=30)
plt.title("ACF Plot")
plt.show()

plot_pacf(df['Close'].dropna(), lags=30)
plt.title("PACF Plot")
plt.show()









df = sheets_dict['DIS']

# Make sure Date column is datetime
df['Date'] = pd.to_datetime(df['Date'])
df.set_index('Date', inplace=True)

# Check
print(df.tail())


#Check for stationary(ADF Test)
result = adfuller(df['Close'].dropna())
print('ADF Statistic:', result[0])
print('p-value:', result[1])

#Making stationary
df['Close_diff'] = df['Close'].diff()
plt.figure(figsize=(12, 6))
plt.plot(df['Close_diff'], label='Differenced Close')
plt.title('Differenced Close Price')
plt.xlabel('Date')
plt.ylabel('Difference')
plt.grid()
plt.legend()
plt.show()


#Plot ACF and PACF
plot_acf(df['Close_diff'].dropna(), lags=30)
plt.show()

plot_pacf(df['Close_diff'].dropna(), lags=30)
plt.show()








