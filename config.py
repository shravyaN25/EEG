"""
Configuration file for EEG Dashboard ML
"""
import os

# Data paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
RAW_DATA_DIR = os.path.join(DATA_DIR, "raw")
PROCESSED_DATA_DIR = os.path.join(DATA_DIR, "processed")

# Model paths
MODEL_DIR = os.path.join(BASE_DIR, "ml")
MODEL_PATH = os.path.join(MODEL_DIR, "eeg_cnn_lstm_model.h5")

# EEG Configuration
SAMPLING_RATE = 250  # Hz
SEGMENT_LENGTH = 4.0  # seconds per segment
SEGMENT_SAMPLES = int(SAMPLING_RATE * SEGMENT_LENGTH)  # 1000 samples per segment
OVERLAP = 0.5  # 50% overlap between segments

# Frequency bands
FREQUENCY_BANDS = {
    "Delta": (0.5, 4),
    "Theta": (4, 8),
    "Alpha": (8, 13),
    "Beta": (13, 30),
    "Gamma": (30, 100)
}

# Model hyperparameters
NUM_CLASSES = 6  # Diabetes, Hypertension, Epilepsy, Anxiety, Depression, None
NUM_CHANNELS = 19  # Standard EEG channels (adjust based on your data)
SEQUENCE_LENGTH = 10  # Number of segments in a sequence for LSTM
CNN_FILTERS = [32, 64, 128]  # CNN filter sizes
CNN_KERNEL_SIZE = 3
LSTM_UNITS = 128
DROPOUT_RATE = 0.3
LEARNING_RATE = 0.001
BATCH_SIZE = 32
EPOCHS = 50

# Disease labels
DISEASE_LABELS = ["Diabetes", "Hypertension", "Epilepsy", "Anxiety", "Depression", "None"]
DISEASE_TO_IDX = {disease: idx for idx, disease in enumerate(DISEASE_LABELS)}
IDX_TO_DISEASE = {idx: disease for idx, disease in enumerate(DISEASE_LABELS)}

# Emotion/Condition labels (matching dashboard)
EMOTION_LABELS = [
    "Deep sleep / unconscious",
    "Relaxed / drowsy",
    "Calm / relaxed but awake",
    "Alert / focused / anxious",
    "Cognitive processing / memory"
]
EMOTION_TO_IDX = {emotion: idx for idx, emotion in enumerate(EMOTION_LABELS)}
IDX_TO_EMOTION = {idx: emotion for idx, emotion in enumerate(EMOTION_LABELS)}

# Model output: predict both disease and emotion
PREDICT_EMOTIONS = True  # Enable emotion prediction

# Preprocessing
NORMALIZE = True
REMOVE_ARTIFACTS = True
BUTTER_ORDER = 4

