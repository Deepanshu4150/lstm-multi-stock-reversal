import pandas as pd
import numpy as np
import ta
from sklearn.preprocessing import MinMaxScaler
import os, glob
import warnings
warnings.filterwarnings("ignore")

class MultiStockDataProcessor:
    def __init__(self, datadirectory="data/raw"):
        self.datadirectory = datadirectory

    def standardize_columns(self, df):
        rename = {}
        for col in df.columns:
            locol = col.lower().replace(" ", "_").replace(".", "").replace("-", "_")
            if locol in ["open", "opening_price"]: rename[col] = "open"
            elif locol in ["high", "highest_price"]: rename[col] = "high"
            elif locol in ["low", "lowest_price"]: rename[col] = "low"
            elif locol in ["close", "closing_price"]: rename[col] = "close"
            elif locol in ["volume", "vol", "qty", "total_traded_quantity"]: rename[col] = "volume"
            elif locol in ["time", "timestamp", "date"]: rename[col] = "time"
        df = df.rename(columns=rename)
        for col in ["open", "high", "low", "close", "volume"]:
            if col not in df.columns:
                df[col] = 0
        return df

    def add_features(self, df):
        df["rsi"] = ta.momentum.RSIIndicator(close=df["close"], window=14, fillna=True).rsi()
        df["macd"] = ta.trend.MACD(close=df["close"], fillna=True).macd_diff()
        df["sma_10"] = ta.trend.sma_indicator(close=df["close"], window=10, fillna=True)
        df["ema_20"] = ta.trend.ema_indicator(close=df["close"], window=20, fillna=True)
        df["atr"] = ta.volatility.AverageTrueRange(high=df["high"], low=df["low"], close=df["close"], fillna=True).average_true_range()
        df["adx"] = ta.trend.ADXIndicator(high=df["high"], low=df["low"], close=df["close"], fillna=True).adx()
        df["roc"] = ta.momentum.ROCIndicator(close=df["close"], fillna=True).roc()
        df["rolling_vol20"] = df["close"].rolling(window=20).std().fillna(0)
        df["rel_close_sma10"] = df["close"] / (df["close"].rolling(window=10).mean().fillna(df["close"].expanding().mean()))
        df["high20"] = df["high"].rolling(window=20).max().fillna(df["high"])
        df["low20"] = df["low"].rolling(window=20).min().fillna(df["low"])
        df["close_off_high"] = df['high20'] - df["close"]
        df["close_off_low"] = df["close"] - df['low20']
        df["bull_candle"] = ((df["close"]-df["open"])/df["open"] > 0.02).astype(int)
        df["volume_zscore"] = ((df["volume"]-df["volume"].rolling(window=20).mean())/df["volume"].rolling(window=20).std()).fillna(0)
        df["hour"] = pd.to_datetime(df['time']).dt.hour if 'time' in df else 0
        df["dayofweek"] = pd.to_datetime(df['time']).dt.dayofweek if 'time' in df else 0
        return df

    def detect_base_formation(self, df, base_window=6, base_tol=0.02):
        closes = df["close"].values
        lows = df["low"].values
        window_std = pd.Series(closes).rolling(base_window).std().values
        result = []
        for i in range(len(df)):
            if i < base_window:
                result.append(False)
                continue
            w_close = closes[i-base_window:i]
            w_low = np.min(lows[i-base_window:i])
            close_tol = np.all(np.abs(w_close - w_low)/w_low < base_tol)
            std_tol = (window_std[i] if not np.isnan(window_std[i]) else 0) < base_tol * np.mean(w_close)
            result.append(close_tol and std_tol)
        return np.array(result)

    def process_all_stocks(self):
        stockfiles = glob.glob(os.path.join(self.datadirectory, "*.csv"))
        dfs = []
        for f in stockfiles:
            df = pd.read_csv(f)
            df = self.standardize_columns(df)
            df = df.dropna(subset=["open", "high", "low", "close", "volume"])
            df = self.add_features(df)
            df["stock"] = os.path.basename(f).replace(".csv","")
            dfs.append(df)
        all_df = pd.concat(dfs, axis=0)
        return all_df

    def create_features_and_targets(self, df, base_window=7, base_tol=0.02):
        base_flags = self.detect_base_formation(df, base_window=base_window, base_tol=base_tol)
        closes = df["close"].values
        lows = df["low"].values
        targets = []
        for i in range(1, len(df)-1):
            if not base_flags[i-1]:
                targets.append(0)
                continue
            base_min = np.min(lows[max(0,i-base_window):i+1])
            next_close = closes[i+1]
            # 1% breakout logic
            if next_close > base_min * 1.01:
                targets.append(1)
            else:
                targets.append(0)
        feature_cols = [
            "open", "high", "low", "close", "volume", "rsi", "macd", "sma_10", "ema_20",
            "atr", "adx", "roc", "rolling_vol20", "rel_close_sma10", "close_off_high", "close_off_low",
            "bull_candle", "volume_zscore", "hour", "dayofweek"
        ]
        features = df.iloc[1:-1][feature_cols].fillna(0).values
        return features, np.array(targets)

    def scale_features(self, features):
        scaler = MinMaxScaler()
        return scaler.fit_transform(features)

    def create_sequences(self, features, targets, seq_length=60):
        X, y = [], []
        for i in range(seq_length, len(features)):
            X.append(features[i-seq_length:i])
            y.append(targets[i])
        return np.array(X), np.array(y)

    def balance_sequences(self, X, y, target_ratio=0.15):
        pos_idx = np.where(y == 1)[0]
        neg_idx = np.where(y == 0)[0]
        n_pos = len(pos_idx)
        n_neg = len(neg_idx)
        desired_pos = max(n_pos, int(n_neg * target_ratio))
        repeats = (desired_pos // n_pos) + 1 if n_pos > 0 else 1
        pos_keep = np.tile(pos_idx, repeats)[:desired_pos]
        all_idx = np.concatenate([neg_idx, pos_keep])
        np.random.shuffle(all_idx)
        print(f"Balanced shape: Negatives={len(neg_idx)}, Positives={len(pos_keep)}, Final={len(all_idx)}")
        return X[all_idx], y[all_idx]
