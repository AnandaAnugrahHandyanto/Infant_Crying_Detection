# src/train_alex.py
"""Train a simple Keras model on the pre‑extracted features.

- Expects ``X_train.npy`` (shape: (num_samples, n_mels)) and ``y_train.npy``
  (integer class labels) in the project root.
- Performs a train/validation split, normalises the features, builds a small
  dense network, trains, prints the final validation accuracy and saves the
  model as ``model_alexnet.h5`` (TensorFlow/Keras format).

Run with:
```
source venv/bin/activate
python -m src.train_alex
```
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split

def load_data():
    """Load ``X_train.npy`` and ``y_train.npy`` from the project root.
    Returns normalized feature matrix X and one‑hot encoded labels y.
    """
    root = os.getcwd()
    x_path = os.path.join(root, "X_train.npy")
    y_path = os.path.join(root, "y_train.npy")
    if not os.path.isfile(x_path) or not os.path.isfile(y_path):
        raise FileNotFoundError("X_train.npy or y_train.npy not found in the project root.")
    X = np.load(x_path)
    y = np.load(y_path)
    # Normalise features (zero‑mean, unit‑variance)
    X = X.astype('float32')
    X = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-7)
    # Convert integer labels to categorical (number of classes inferred)
    num_classes = len(np.unique(y))
    y_cat = to_categorical(y, num_classes=num_classes)
    return X, y_cat, num_classes

def build_model(input_dim, num_classes):
    """Construct a small fully‑connected network.
    The architecture is intentionally lightweight given the modest dataset size.
    """
    model = Sequential([
        Dense(256, activation='relu', input_shape=(input_dim,)),
        Dropout(0.3),
        Dense(128, activation='relu'),
        Dropout(0.3),
        Dense(num_classes, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model

def main():
    X, y, num_classes = load_data()
    # Split into training and validation sets (80/20 stratified)
    # Use integer class indices for stratification (y is one‑hot encoded)
    y_int = np.argmax(y, axis=1)
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y_int
    )
    model = build_model(input_dim=X.shape[1], num_classes=num_classes)
    # Train – modest number of epochs should be sufficient for a proof‑of‑concept
    history = model.fit(
        X_train, y_train,
        epochs=30,
        batch_size=32,
        validation_data=(X_val, y_val),
        verbose=2
    )
    # Evaluate on the validation set
    loss, acc = model.evaluate(X_val, y_val, verbose=0)
    print(f"Final validation accuracy: {acc:.4f}")
    # Save the trained Keras model
    model_path = os.path.join(os.getcwd(), "model_alexnet.h5")
    model.save(model_path)
    print(f"Model saved to {model_path}")

if __name__ == "__main__":
    main()
