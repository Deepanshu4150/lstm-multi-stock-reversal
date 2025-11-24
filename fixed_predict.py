import numpy as np
import pandas as pd
import tensorflow as tf
import sys
sys.path.append('src')

def test_with_training_pipeline():
    """Test using the actual training components"""
    
    print("🔧 TESTING WITH PROPER TRAINING PIPELINE")
    print("=" * 50)
    
    # Load model
    model = tf.keras.models.load_model('models/best_trend_reversal_model.h5')
    print("✅ Model loaded")
    
    # Use the actual training processor
    from multi_stock_processor import MultiStockDataProcessor
    
    processor = MultiStockDataProcessor()
    
    # Test with a file that worked during training
    csv_path = "data/raw/NSE_MARICO, 15.csv"
    
    print(f"📊 Processing: {csv_path}")
    
    # Use the SAME processing pipeline as training
    df = processor.process_single_stock(csv_path)
    
    if df is not None:
        print(f"✅ Processed {len(df)} records")
        
        # Get last 200 records for testing
        recent_data = df.tail(200)
        
        # Create features using SAME method as training
        features, targets, stock_names, dates = processor.create_features_and_targets(
            recent_data, stock_name="MARICO"
        )
        
        if features is not None:
            print(f"✅ Created {len(features)} feature vectors")
            
            # Check feature statistics
            print(f"📊 Feature stats:")
            print(f"   Mean: {np.mean(features):.4f}")
            print(f"   Std: {np.std(features):.4f}")
            print(f"   Min: {np.min(features):.4f}")
            print(f"   Max: {np.max(features):.4f}")
            
            # This should reveal if features are in reasonable ranges
            
            # For now, let's create some dummy "good" features
            # to test if model can give varied predictions
            print("\n🧪 TESTING WITH DUMMY VARIED DATA")
            
            # Create 5 different dummy sequences
            dummy_sequences = []
            for i in range(5):
                # Create varied dummy data
                seq = np.random.normal(i*0.1, 1.0, (60, 39))
                dummy_sequences.append(seq)
            
            dummy_X = np.array(dummy_sequences)
            
            predictions = model.predict(dummy_X, verbose=0)
            
            print("🎯 DUMMY DATA PREDICTIONS:")
            for i, pred in enumerate(predictions):
                prob = pred[0]
                conf = abs(prob - 0.5) * 2
                trend = "📈 Reversal" if prob > 0.5 else "📉 No Reversal"
                print(f"   Seq {i+1}: {trend} (Prob: {prob:.4f}, Conf: {conf:.4f})")
            
            # Check if we get variation
            probs = [p[0] for p in predictions]
            variation = np.std(probs)
            print(f"\n📈 Prediction variation: {variation:.6f}")
            
            if variation < 0.001:
                print("❌ PROBLEM: No variation in predictions")
                print("   Model is stuck predicting same value")
            else:
                print("✅ Good: Model shows prediction variation")
        
        else:
            print("❌ Feature creation failed")
    else:
        print("❌ Data processing failed")

if __name__ == "__main__":
    test_with_training_pipeline()
