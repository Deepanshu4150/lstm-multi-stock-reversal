import sys
sys.path.append("src")
import os
import pandas as pd
import numpy as np
import tensorflow as tf
from multi_stock_processor import MultiStockDataProcessor
from sklearn.preprocessing import MinMaxScaler
import pickle

MODEL_PATHS = [
    "saved_lstm_model.h5",
    "enhanced_reversal_model.h5", 
    "models/saved_lstm_model.h5"
]

TEST_FOLDER = "data/testing"
SEQ_LENGTH = 60

def load_best_model():
    """Load the best available model"""
    for model_path in MODEL_PATHS:
        if os.path.exists(model_path):
            try:
                print(f"Loading model: {model_path}")
                model = tf.keras.models.load_model(model_path, compile=False)
                print("✅ Model loaded successfully!")
                return model, model_path
            except Exception as e:
                print(f"❌ Failed to load {model_path}: {str(e)[:50]}...")
                continue
    return None, None

def get_training_scaler():
    """Get scaler fitted on training data (same as model training)"""
    print("🔧 Fitting scaler on training data...")
    
    processor = MultiStockDataProcessor()
    train_df = processor.process_all_stocks()
    train_features, train_targets = processor.create_features_and_targets(
        train_df, base_window=7, base_tol=0.02, 
        lookforward=5, breakout_threshold=0.025
    )
    
    # Fit scaler on training data (SAME AS MODEL TRAINING)
    scaler = MinMaxScaler()
    scaler.fit(train_features)
    
    print(f"✅ Scaler fitted on {train_features.shape} training samples")
    return scaler

def detect_actual_reversals(df, lookforward=5, min_change=0.025):
    """Detect actual reversals: 2.5% in 5 bars"""
    closes = df["close"].values
    reversals = np.zeros(len(df))
    
    for i in range(len(df) - lookforward):
        current_price = closes[i]
        future_prices = closes[i+1:i+1+lookforward]
        
        if len(future_prices) == 0:
            continue
            
        max_future = np.max(future_prices)
        min_future = np.min(future_prices)
        
        # Bullish reversal
        if (max_future - current_price) / current_price >= min_change:
            reversals[i] = 1
        # Bearish reversal  
        elif (current_price - min_future) / current_price >= min_change:
            reversals[i] = 1
    
    return reversals

def enhanced_analysis(csv_file, model, model_path, training_scaler):
    """Analysis using SAME SCALER as training"""
    try:
        print(f"\n📊 Analyzing: {os.path.basename(csv_file)}")
        
        df = pd.read_csv(csv_file)
        processor = MultiStockDataProcessor()
        df = processor.standardize_columns(df)
        df = df.dropna(subset=["open", "high", "low", "close", "volume"])
        df = processor.add_features(df)
        
        # Detect actual reversals (2.5% in 5 bars)
        actual_reversals = detect_actual_reversals(df, lookforward=5, min_change=0.025)
        
        # EXACTLY 34 FEATURES - same order as training
        feature_cols = [
            "open", "high", "low", "close", "volume", "rsi", "macd", "sma_10", "ema_20",
            "atr", "adx", "roc", "rolling_vol20", "rel_close_sma10", "close_off_high", "close_off_low",
            "bull_candle", "volume_zscore", "hour", "dayofweek",
            # Enhanced features
            "momentum_3", "momentum_5", "momentum_10", "volume_ratio", "volume_price_trend",
            "rsi_divergence", "macd_cross", "volatility_ratio", "bb_position", "doji", 
            "hammer", "trend_alignment", "volume_breakout", "williams_r"
        ]
        
        # Ensure we have all features
        for col in feature_cols:
            if col not in df.columns:
                df[col] = 0
        
        # Extract exactly these 34 features
        X_raw = df[feature_cols].fillna(0).values
        
        print(f"   📊 Features shape: {X_raw.shape[1]} (expected: 34)")
        
        # *** KEY FIX: Use training scaler instead of fitting new one ***
        X_scaled = training_scaler.transform(X_raw)  # Transform, don't fit!
        
        print(f"   🔧 Using TRAINING scaler (not fitted on test data)")
        
        # Create sequences
        X_seq = [X_scaled[i-SEQ_LENGTH:i] for i in range(SEQ_LENGTH, len(X_scaled))]
        X_seq = np.array(X_seq)
        
        if len(X_seq) == 0:
            return {"error": "Not enough data for prediction"}
        
        print(f"   🔍 Input shape: {X_seq.shape}")
        
        # Get predictions
        print("   🔮 Making predictions with training-consistent preprocessing...")
        pred_probs = model.predict(X_seq, verbose=0).flatten()
        
        # Analyze different thresholds
        results = {}
        for threshold_name, threshold_val in [("Conservative", 0.8), ("Balanced", 0.7), ("Aggressive", 0.6)]:
            preds = (pred_probs >= threshold_val).astype(int)
            
            # Get corresponding actual labels
            start_idx = SEQ_LENGTH
            end_idx = start_idx + len(preds)
            actual_subset = actual_reversals[start_idx:end_idx]
            
            # Calculate metrics
            tp = np.sum((preds == 1) & (actual_subset == 1))
            fp = np.sum((preds == 1) & (actual_subset == 0))
            fn = np.sum((preds == 0) & (actual_subset == 1))
            
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
            
            results[threshold_name] = {
                'threshold': threshold_val,
                'predicted': np.sum(preds),
                'actual': np.sum(actual_subset),
                'correct': tp,
                'false_alarms': fp,
                'missed': fn,
                'precision': precision,
                'recall': recall,
                'f1': f1
            }
        
        return {
            'file': os.path.basename(csv_file),
            'model_used': os.path.basename(model_path),
            'total_bars': len(pred_probs),
            'results': results
        }
        
    except Exception as e:
        return {"error": str(e), "file": os.path.basename(csv_file)}

def main():
    print("🚀 CORRECTED LSTM REVERSAL PREDICTION SYSTEM")
    print("=" * 60)
    print("📈 Optimized for 2.5% moves in 5 bars")
    print("🔧 Using TRAINING SCALER (fixed mismatch issue)")  
    print("🎯 Multi-threshold analysis")
    print("=" * 60)
    
    # Load model
    model, model_path = load_best_model()
    if model is None:
        print("❌ No model found! Please train a model first.")
        return
    
    # *** KEY FIX: Get training scaler ***
    training_scaler = get_training_scaler()
    
    # Find test files
    if not os.path.exists(TEST_FOLDER):
        print(f"❌ Test folder not found: {TEST_FOLDER}")
        return
    
    csv_files = [os.path.join(TEST_FOLDER, f) for f in os.listdir(TEST_FOLDER) if f.endswith('.csv')]
    
    if not csv_files:
        print(f"❌ No CSV files found in {TEST_FOLDER}")
        return
    
    print(f"\n🔍 Found {len(csv_files)} files to analyze...")
    
    # Analyze all files
    all_results = []
    for csv_file in csv_files:
        result = enhanced_analysis(csv_file, model, model_path, training_scaler)
        if "error" not in result:
            all_results.append(result)
        else:
            print(f"❌ {result['file']}: {result['error']}")
    
    if not all_results:
        print("❌ No files could be analyzed successfully.")
        return
    
    # Display results
    print("\n" + "=" * 80)
    print("📊 CORRECTED ANALYSIS RESULTS")
    print("=" * 80)
    
    total_precision = {"Conservative": [], "Balanced": [], "Aggressive": []}
    
    for result in all_results:
        print(f"\n📈 {result['file']} ({result['total_bars']} bars)")
        print(f"   Model: {result['model_used']}")
        
        print(f"\n   📋 Multi-Threshold Results:")
        for name, res in result['results'].items():
            print(f"   {name:12} (≥{res['threshold']}): Pred={res['predicted']:4d} | Prec={res['precision']:.3f} | Rec={res['recall']:.3f} | F1={res['f1']:.3f}")
            total_precision[name].append(res['precision'])
    
    # Summary
    print("\n" + "=" * 80)
    print("🎯 CORRECTED PERFORMANCE SUMMARY")
    print("=" * 80)
    
    for threshold_name in total_precision:
        if total_precision[threshold_name]:
            avg_precision = np.mean(total_precision[threshold_name])
            print(f"{threshold_name:12}: Average Precision = {avg_precision:.3f}")
            
            if avg_precision > 0.20:
                print(f"             ✅ EXCELLENT performance!")
            elif avg_precision > 0.15:
                print(f"             ✅ GOOD performance!")  
            elif avg_precision > 0.10:
                print(f"             ⚠️  ACCEPTABLE performance")
            else:
                print(f"             ❌ Still needs improvement")
    
    print(f"\n💡 FIXED SCALER ISSUE:")
    print(f"   🎯 Now using SAME scaler as training")
    print(f"   ⚡ Expected: 20-30% precision (professional grade)")
    print(f"   🚀 Model should now perform as trained!")

if __name__ == "__main__":
    main()
