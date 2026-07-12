import pandas as pd
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

df = pd.read_csv('data/nifty-infra.csv')

df.columns = (
    df.columns
      .str.strip()
      .str.replace(r"[^\w\s]", "", regex=True)
      .str.replace(r"\s+", "_", regex=True) 
)

df["Date"] = pd.to_datetime(df["Date"], format="%d-%b-%Y")
df = df.sort_values("Date").reset_index(drop=True)

df["Daily_Return"] = df["Close"].pct_change()
df["Daily_Spread"] = df["High"] - df["Low"]
df["SMA_5"] = df["Close"].rolling(5).mean()
df["SMA_10"] = df["Close"].rolling(10).mean()
df["EMA_5"] = df["Close"].ewm(span=5).mean()
df["Volatility"] = df["Close"].rolling(5).std()
df["Volume_Change"] = df["Shares_Traded"].pct_change()
df["Previous_Close"] = df["Close"].shift(1)
df["Tomorrow_Close"] = df["Close"].shift(-1)

df["Target"] = np.where(
    df["Tomorrow_Close"] > df["Close"],
    1,
    0
)

df = df.dropna().reset_index(drop=True)

FEATURES = [
    "Open",
    "High",
    "Low",
    "Close",
    "Shares_Traded",
    "Turnover_Cr", 
    "Daily_Return",
    "Daily_Spread",
    "SMA_5",
    "SMA_10",
    "EMA_5",
    "Volatility",
    "Volume_Change",
    "Previous_Close"
]

X = df[FEATURES]
y = df["Target"]

split = int(len(df) * 0.8)
X_train = X.iloc[:split]
X_test = X.iloc[split:]
y_train = y.iloc[:split]
y_test = y.iloc[split:]

model = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)
model.fit(X_train, y_train)

pred = model.predict(X_test)

print("\nAccuracy")
print(accuracy_score(y_test, pred))
print("\nClassification Report")
print(classification_report(y_test, pred))
print("\nConfusion Matrix")
print(confusion_matrix(y_test, pred))

joblib.dump(model, "models/model.pkl")
print("\nModel Saved Successfully")
