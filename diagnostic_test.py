import sys
sys.path.append("src")
import pandas as pd
import numpy as np
from multi_stock_processor import MultiStockDataProcessor
import tensorflow as tf

def diagnose_feature_generation():
    """Check exactly what features are being generated"""
    
    print("🔬 DIAGNOSTIC: Feature Generation Analysis")
    print("=" * 60)
    
    # Load a test file
    test_file = "data/testing/NSE_POWERGRID, 15.csv"
    
    if not os.path.exists(test_file):
        test_file = "data/testing/NSE_NESTLEIND, 15.csv"
    
    print(f"📊 Analyzing: {test_file}")
    
    df = pd.read_csv(test_file)
    processor = MultiStockDataProcessor()
    df = processor.standardize_columns(df)
    df = df.dropna(subset=["open", "high", "low", "close", "volume"])
    
    print(f"Raw data shape: {df.shape}")
    
    # Add features
    df = processor.add_features(df)
    
    print(f"After feature engineering: {df.shape}")
    print(f"All columns ({len(df.columns)}):")
    for i, col in enumerate(df.columns):
        print(f"  {i+1:2d}. {col}")
    
    # Test feature extraction logic
    features, targets = processor.create_features_and_targets(
        df, base_window=7, base_tol=0.02, 
        lookforward=5, breakout_threshold=0.025
    )
    
    print(f"\nFeature extraction:")
    print(f"Features shape: {features.shape}")
    print(f"Targets shape: {targets.shape}")
    print(f"Positive targets: {np.sum(targets)} ({np.sum(targets)/len(targets)*100:.3f}%)")
    
    # Show some actual reversal examples
    reversal_indices = np.where(targets == 1)[0]
    print(f"\nFirst 5 reversal examples (indices): {reversal_indices[:5]}")
    
    return df, features, targets

def check_training_vs_test_data():
    """Compare training and test data characteristics"""
    
    print("\n🔬 DIAGNOSTIC: Training vs Test Data")
    print("=" * 60)
    
    # Check training data
    processor = MultiStockDataProcessor()
    try:
        train_df = processor.process_all_stocks()
        train_features, train_targets = processor.create_features_and_targets(
            train_df, base_window=7, base_tol=0.02, 
            lookforward=5, breakout_threshold=0.025
        )
        
        print(f"Training data:")
        print(f"  Stocks processed: {len(train_df['stock'].unique()) if 'stock' in train_df else 'Unknown'}")
        print(f"  Total bars: {len(train_df)}")
        print(f"  Features shape: {train_features.shape}")
        print(f"  Positive ratio: {np.sum(train_targets)/len(train_targets)*100:.3f}%")
        
    except Exception as e:
        print(f"Training data check failed: {e}")
    
    # Check test data
    test_files = ["data/testing/NSE_POWERGRID, 15.csv", "data/testing/NSE_NESTLEIND, 15.csv"]
    
    for test_file in test_files:
        if os.path.exists(test_file):
            df = pd.read_csv(test_file)
            processor_test = MultiStockDataProcessor()
            df = processor_test.standardize_columns(df)
            df = df.dropna(subset=["open", "high", "low", "close", "volume"])
            df = processor_test.add_features(df)
            
            test_features, test_targets = processor_test.create_features_and_targets(
                df, base_window=7, base_tol=0.02, 
                lookforward=5, breakout_threshold=0.025
            )
            
            print(f"\nTest data ({test_file}):")
            print(f"  Total bars: {len(df)}")
            print(f"  Features shape: {test_features.shape}")
            print(f"  Positive ratio: {np.sum(test_targets)/len(test_targets)*100:.3f}%")
            print(f"  Actual reversals found: {np.sum(test_targets)}")

def load_and_test_model():
    """Test model with same preprocessing as training"""
    
    print("\n🔬 DIAGNOSTIC: Model Testing")
    print("=" * 60)
    
    # Load model
    model = tf.keras.models.load_model("saved_lstm_model.h5", compile=False)
    print("✅ Model loaded")
    
    # Load training data to get scaler parameters
    processor = MultiStockDataProcessor()
    train_df = processor.process_all_stocks()
    train_features, train_targets = processor.create_features_and_targets(
        train_df, base_window=7, base_tol=0.02, 
        lookforward=5, breakout_threshold=0.025
    )
    
    # Scale training features to get scaler
    from sklearn.preprocessing import MinMaxScaler
    scaler = MinMaxScaler()
    train_features_scaled = scaler.fit_transform(train_features)
    
    print(f"Training scaler fit on {train_features_scaled.shape} features")
    
    # Now test on validation data (last 20% of training)
    SEQ_LENGTH = 60
    X, y = processor.create_sequences(train_features_scaled, train_targets, SEQ_LENGTH)
    
    # Use last 20% as validation
    split_idx = int(len(X) * 0.8)
    X_val, y_val = X[split_idx:], y[split_idx:]
    
    print(f"Validation set: {X_val.shape}")
    
    # Predict on validation set
    val_preds = model.predict(X_val, verbose=0).flatten()
    
    # Test thresholds
    for threshold in [0.6, 0.7, 0.8]:
        binary_preds = (val_preds >= threshold).astype(int)
        tp = np.sum((binary_preds == 1) & (y_val == 1))
        fp = np.sum((binary_preds == 1) & (y_val == 0))
        fn = np.sum((binary_preds == 0) & (y_val == 1))
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        
        print(f"Validation threshold {threshold}: Precision={precision:.3f}, Recall={recall:.3f}")

if __name__ == "__main__":
    import os
    
    print("🚀 LSTM MODEL DIAGNOSTIC SUITE")
    print("=" * 60)
    
    diagnose_feature_generation()
    check_training_vs_test_data() 
    load_and_test_model()
    
    print("\n🎯 ANALYSIS COMPLETE!")
    print("Check output above to identify the mismatch.")
