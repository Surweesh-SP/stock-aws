import pandas as pd

def prepare_features(data):

    open_price = data["Open"]
    high = data["High"]
    low = data["Low"]
    close = data["Close"]
    shares = data["Shares_Traded"]
    turnover = data["Turnover_Cr"]

    daily_return = (close - open_price) / open_price

    daily_spread = high - low

    sma5 = close

    sma10 = close

    ema5 = close

    volatility = daily_spread

    volume_change = 0

    previous_close = close

    return [
        open_price,
        high,
        low,
        close,
        shares,
        turnover,
        daily_return,
        daily_spread,
        sma5,
        sma10,
        ema5,
        volatility,
        volume_change,
        previous_close
    ]