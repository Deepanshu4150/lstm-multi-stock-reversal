import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, BatchNormalization, Dense, Dropout
from tensorflow.keras.optimizers import Adam

class AdvancedLSTMModel:
    def __init__(self, seq_length=60, n_features=20):
        self.seq_length = seq_length
        self.n_features = n_features
        self.model = self.build_model()
    
    def build_model(self):
        model = Sequential()
        model.add(LSTM(128, return_sequences=True, input_shape=(self.seq_length, self.n_features)))
        model.add(BatchNormalization())
        model.add(Dropout(0.3))
        model.add(LSTM(64))
        model.add(BatchNormalization())
        model.add(Dropout(0.2))
        model.add(Dense(32, activation='relu'))
        model.add(Dropout(0.2))
        model.add(Dense(1, activation='sigmoid'))
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='binary_crossentropy',
            metrics=['accuracy', 'Precision', 'Recall']
        )
        return model
    
    def fit(self, X_train, y_train, X_val, y_val, epochs=40, batch_size=64):
        callbacks = [
            tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True),
            tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-5)
        ]
        history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=2
        )
        return history

    def evaluate(self, X_test, y_test):
        results = self.model.evaluate(X_test, y_test, verbose=0)
        print("Test results:", dict(zip(self.model.metrics_names, results)))
        return results

    def predict(self, X):
        return self.model.predict(X)
