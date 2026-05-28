# convert_model.py
"""Convert a Keras .h5 model to TensorFlow Lite Micro format.

Requirements:
- TensorFlow (for conversion). If TensorFlow is not installed, this script will raise an ImportError.
- The source model file should be named `model_alexnet.h5` and located in the same directory.
- The script outputs `model.tflite` and then creates a C header `model.h` containing the byte array.
"""
import os
import subprocess

# Ensure TensorFlow is available
try:
    import tensorflow as tf
except ImportError as e:
    raise ImportError("TensorFlow is required for model conversion. Install it in the virtual environment.") from e

# Paths
MODEL_H5 = "model_alexnet.h5"
TFLITE_MODEL = "model.tflite"
C_HEADER = "model.h"

if not os.path.isfile(MODEL_H5):
    raise FileNotFoundError(f"Source model '{MODEL_H5}' not found in the current directory.")

# Load the Keras model
print(f"Loading Keras model from {MODEL_H5} ...")
keras_model = tf.keras.models.load_model(MODEL_H5)

# Create a TFLite converter with default optimizations
converter = tf.lite.TFLiteConverter.from_keras_model(keras_model)
converter.experimental_new_converter = True
converter.optimizations = [tf.lite.Optimize.DEFAULT]

print("Converting to TensorFlow Lite format ...")
tflite_bytes = converter.convert()

# Write the .tflite file
with open(TFLITE_MODEL, "wb") as f:
    f.write(tflite_bytes)
print(f"Saved TFLite model to {TFLITE_MODEL}")

# Generate C header using xxd
print(f"Generating C header {C_HEADER} with xxd ...")
subprocess.run(["xxd", "-i", TFLITE_MODEL], check=True, stdout=open(C_HEADER, "w"))
print(f"C header generated: {C_HEADER}")
