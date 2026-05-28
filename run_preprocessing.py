# run_preprocessing.py
"""Run preprocessing on all audio files in the dataset.

- Reads audio files (.wav, .ogg, .m4a) from the four sub‑folders of
  ``dataset/``: ``cry``, ``no_cry``, ``environment`` and ``quiet``.
- For each file a mel‑spectrogram is computed (using the same hyper‑parameters
  as ``src.preprocessing``) and the mean across the time axis is taken to obtain
  a fixed‑size feature vector of length ``n_mels``.
- Feature vectors are stacked into ``X_train`` and corresponding integer class
  labels are stored in ``y_train`` (``cry``=0, ``no_cry``=1, ``environment``=2,
  ``quiet``=3).
- The resulting matrices are saved as ``X_train.npy`` and ``y_train.npy`` in the
  project root, ready to be loaded by ``src.train_alex`` or any other model.

The script can be executed directly:
```
source venv/bin/activate
python run_preprocessing.py
```
"""

import os
import glob
import numpy as np
import librosa

# Import the preprocessing module for completeness (not directly used here)
# but ensures that any required side‑effects or utilities are available.
from src import preprocessing as src_preproc  # noqa: F401

# ---------------------------------------------------------------------------
# Configuration – adjust if you wish to change feature extraction parameters.
# ---------------------------------------------------------------------------
# These match the hyper‑parameters used in ``src.preprocessing``.
N_FFT = 1764
HOP_LENGTH = 882
N_MELS = 128

# Mapping from folder name to numeric class label.
LABEL_MAP = {
    "cry": 0,
    "no_cry": 1,
    "environment": 2,
    "quiet": 3,
}

# Root of the dataset relative to this script.
DATASET_ROOT = os.path.join(os.getcwd(), "dataset")

def collect_audio_files():
    """Collect audio file paths and their labels.

    Returns
    -------
    List[Tuple[str, int]]
        A list of ``(file_path, label)`` pairs.
    """
    audio_paths = []
    # Walk through each known sub‑folder.
    for subfolder, label in LABEL_MAP.items():
        folder_path = os.path.join(DATASET_ROOT, subfolder)
        # Accept common audio extensions, case‑insensitive.
        pattern = os.path.join(folder_path, "*.[Ww][Aa][Vv]")
        audio_paths.extend([(p, label) for p in glob.glob(pattern)])
        pattern = os.path.join(folder_path, "*.[Oo][Gg][Gg]")
        audio_paths.extend([(p, label) for p in glob.glob(pattern)])
        pattern = os.path.join(folder_path, "*.[Mm][4][Aa]")
        audio_paths.extend([(p, label) for p in glob.glob(pattern)])
    return audio_paths

def extract_feature(file_path: str) -> np.ndarray:
    """Load an audio file and return a fixed‑size feature vector.

    The function loads the audio with ``librosa.load`` (default sampling rate),
    computes a mel‑spectrogram using the hyper‑parameters above, converts it to
    dB scale, and finally averages over the time dimension to obtain a vector of
    length ``N_MELS``.
    """
    y, sr = librosa.load(file_path, sr=None)  # Preserve original sampling rate.
    # Compute mel‑spectrogram.
    S = librosa.feature.melspectrogram(
        y=y,
        sr=sr,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
    )
    # Convert power spectrogram to decibel units.
    S_db = librosa.power_to_db(S, ref=np.max)
    # Mean across time frames – yields a consistent (N_MELS,) vector.
    feature = np.mean(S_db, axis=1)
    return feature

def main():
    audio_files = collect_audio_files()
    if not audio_files:
        print("No audio files found – check the dataset path.")
        return

    print(f"Found {len(audio_files)} audio files. Extracting features …")
    X_list = []
    y_list = []
    for idx, (fp, label) in enumerate(audio_files, start=1):
        try:
            feat = extract_feature(fp)
            X_list.append(feat)
            y_list.append(label)
        except Exception as e:
            # Log the problematic file but continue processing the rest.
            print(f"[Warning] Failed to process '{fp}': {e}")
        if idx % 50 == 0:
            print(f"  Processed {idx}/{len(audio_files)} files …")

    X = np.stack(X_list)
    y = np.array(y_list, dtype=np.int64)
    # Save the matrices.
    np.save("X_train.npy", X)
    np.save("y_train.npy", y)
    print("Feature extraction completed.")
    print(f"X shape: {X.shape}, y shape: {y.shape}")
    print("Saved to X_train.npy and y_train.npy in the project root.")

if __name__ == "__main__":
    main()
