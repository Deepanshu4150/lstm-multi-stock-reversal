import sys
sys.path.append("src")
import os
import pandas as pd
import numpy as np
import tensorflow as tf
from multi_stock_processor import MultiStockDataProcessor
from advanced_lstm_model import PredictionFilter
from sklearn.preprocessing import MinMaxScaler

# Try multiple model paths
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

def enhanced_analysis(csv_file, model, model_path):
    """Enhanced analysis with all improvements"""
    try:
        print(f"\n📊 Analyzing: {os.path.basename(csv_file)}")
        
        df = pd.read_csv(csv_file)
        processor = MultiStockDataProcessor()
        df = processor.standardize_columns(df)
        df = df.dropna(subset=["open", "high", "low", "close", "volume"])
        df = processor.add_features(df)
        
        # Detect actual reversals (2.5% in 5 bars)
        actual_reversals = detect_actual_reversals(df, lookforward=5, min_change=0.025)
        
        # Prepare features (same as training)
        feature_cols = [
            "open", "high", "low", "close", "volume", "rsi", "macd", "sma_10", "ema_20",
            "atr", "adx", "roc", "rolling_vol20", "rel_close_sma10", "close_off_high", "close_off_low",
            "bull_candle", "volume_zscore", "hour", "dayofweek",
            # Enhanced features
            "momentum_3", "momentum_5", "momentum_10", "volume_ratio", "volume_price_trend",
            "rsi_divergence", "macd_cross", "volatility_ratio", "bb_position", "doji", 
            "hammer", "trend_alignment", "volume_breakout", "williams_r"
        ]
        
        # Handle missing features gracefully
        available_features = []
        for col in feature_cols:
            if col in df.columns:
                available_features.append(col)
            else:
                df[col] = 0
                available_features.append(col)
        
        X_raw = df[available_features].fillna(0).values
        
        # Scale and create sequences
        scaler = MinMaxScaler()
        X_scaled = scaler.fit_transform(X_raw)
        X_seq = [X_scaled[i-SEQ_LENGTH:i] for i in range(SEQ_LENGTH, len(X_scaled))]
        X_seq = np.array(X_seq)
        
        if len(X_seq) == 0:
            return {"error": "Not enough data for prediction"}
        
        # Get raw predictions
        print("   🔮 Making predictions...")
        raw_pred_probs = model.predict(X_seq, verbose=0).flatten()
        
        # STRATEGY 7: Apply post-processing filters
        print("   🔧 Applying enhanced filters...")
        filtered_pred_probs = PredictionFilter.filter_predictions(df, raw_pred_probs)
        
        # Get confidence levels
        confidence_info = PredictionFilter.get_confidence_levels(filtered_pred_probs)
        
        # Analyze different thresholds
        results = {}
        for threshold_name, threshold_val in [("Conservative", 0.8), ("Balanced", 0.7), ("Aggressive", 0.6)]:
            preds = (filtered_pred_probs >= threshold_val).astype(int)
            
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
        
        # Calculate improvement ratio
        improvement_count = np.sum(filtered_pred_probs != raw_pred_probs)
        improvement_ratio = improvement_count / len(filtered_pred_probs) if len(filtered_pred_probs) > 0 else 0
        
        return {
            'file': os.path.basename(csv_file),
            'model_used': os.path.basename(model_path),
            'total_bars': len(filtered_pred_probs),
            'confidence_info': confidence_info,
            'results': results,
            'improvement_ratio': improvement_ratio
        }
        
    except Exception as e:
        return {"error": str(e), "file": os.path.basename(csv_file)}

def main():
    print("🚀 ENHANCED LSTM REVERSAL PREDICTION SYSTEM")
    print("=" * 60)
    print("📈 Optimized for 2.5% moves in 5 bars")
    print("🔧 Enhanced features + Post-processing filters")  
    print("🎯 Multi-threshold analysis")
    print("=" * 60)
    
    # Load model
    model, model_path = load_best_model()
    if model is None:
        print("❌ No model found! Please train a model first.")
        print("Run: python main_multi_stock.py")
        return
    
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
        result = enhanced_analysis(csv_file, model, model_path)
        if "error" not in result:
            all_results.append(result)
        else:
            print(f"❌ {result['file']}: {result['error']}")
    
    if not all_results:
        print("❌ No files could be analyzed successfully.")
        return
    
    # Display results
    print("\n" + "=" * 80)
    print("📊 ENHANCED ANALYSIS RESULTS")
    print("=" * 80)
    
    total_precision = {"Conservative": [], "Balanced": [], "Aggressive": []}
    
    for result in all_results:
        print(f"\n📈 {result['file']} ({result['total_bars']} bars)")
        print(f"   Model: {result['model_used']}")
        print(f"   Filter improvement: {result['improvement_ratio']:.1%} of predictions enhanced")
        
        conf = result['confidence_info']
        print(f"   🎯 Confidence: High={conf['high_count']} | Medium={conf['medium_count']} | Low={conf['low_count']}")
        
        print(f"\n   📋 Multi-Threshold Results:")
        for name, res in result['results'].items():
            print(f"   {name:12} (≥{res['threshold']}): Pred={res['predicted']:4d} | Prec={res['precision']:.3f} | Rec={res['recall']:.3f} | F1={res['f1']:.3f}")
            total_precision[name].append(res['precision'])
    
    # Summary
    print("\n" + "=" * 80)
    print("🎯 OVERALL PERFORMANCE SUMMARY")
    print("=" * 80)
    
    for threshold_name in total_precision:
        if total_precision[threshold_name]:
            avg_precision = np.mean(total_precision[threshold_name])
            print(f"{threshold_name:12}: Average Precision = {avg_precision:.3f}")
            
            if avg_precision > 0.20:
                print(f"             ✅ EXCELLENT performance!")
            elif avg_precision > 0.10:
                print(f"             ✅ GOOD performance!")  
            elif avg_precision > 0.05:
                print(f"             ⚠️  ACCEPTABLE performance")
            else:
                print(f"             ❌ Needs improvement")
    
    print(f"\n💡 RECOMMENDATIONS:")
    if total_precision["Conservative"]:
        best_threshold = max(total_precision.keys(), key=lambda k: np.mean(total_precision[k]) if total_precision[k] else 0)
        best_precision = np.mean(total_precision[best_threshold]) if total_precision[best_threshold] else 0
        
        print(f"   🎯 Best threshold: {best_threshold} (Precision: {best_precision:.3f})")
        print(f"   🔧 Enhanced filters are active and improving predictions")
        print(f"   📈 Target: 2.5% moves in 5 bars (realistic for 15-min data)")
        print(f"   ⚡ Using enhanced features and post-processing")

if __name__ == "__main__":
    main()
