import numpy as np
from sklearn.model_selection import train_test_split
from src.multi_stock_processor import MultiStockDataProcessor
from src.advanced_lstm_model import AdvancedLSTMModel

def main():
    processor = MultiStockDataProcessor(datadirectory="data/raw")
    
    print("Processing all stocks and adding features...")
    all_df = processor.process_all_stocks()
    
    print("Creating features and targets...")
    features, targets = processor.create_features_and_targets(all_df)
    features = processor.scale_features(features)
    
    print("Creating LSTM sequences...")
    X, y = processor.create_sequences(features, targets, seq_length=60)
    
    print("Balancing sequences...")
    X_bal, y_bal = processor.balance_sequences(X, y, target_ratio=0.20)
    
    print("Splitting into train/val/test...")
    X_train, X_temp, y_train, y_temp = train_test_split(X_bal, y_bal, test_size=0.3, random_state=42, stratify=y_bal)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)
    
    print(f"Train samples: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
    
    model = AdvancedLSTMModel(seq_length=X.shape[1], n_features=X.shape[2])
    print("Training model...")
    history = model.fit(X_train, y_train, X_val, y_val, epochs=40, batch_size=64)
    
    print("Evaluating model...")
    model.evaluate(X_test, y_test)
    
    print("Example predictions on test set:")
    y_pred = model.predict(X_test[:10])
    print(np.round(y_pred.flatten(), 3))

if __name__ == "__main__":
    main()
