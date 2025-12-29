"""
Training script for EEG CNN-LSTM model
"""
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.utils import to_categorical
import sys

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from ml.model import get_model
from processing.signal_processing import preprocess_eeg_signal
from processing.features import prepare_sequences


def load_and_prepare_data(data_dir, csv_files=None):
    """
    Load and prepare EEG data for training
    
    Args:
        data_dir: directory containing CSV files
        csv_files: list of CSV file paths (optional)
    
    Returns:
        X: numpy array of shape (n_samples, sequence_length, segment_length, n_channels)
        y: numpy array of labels (categorical)
        labels: list of disease labels
    """
    if csv_files is None:
        # Look for CSV files in data directory
        csv_files = []
        for root, dirs, files in os.walk(data_dir):
            for file in files:
                if file.endswith('.csv'):
                    csv_files.append(os.path.join(root, file))
    
    if len(csv_files) == 0:
        raise ValueError("No CSV files found. Please provide EEG data files.")
    
    X_list = []
    y_list = []
    
    print(f"Loading {len(csv_files)} files...")
    
    for csv_file in csv_files:
        try:
            # Read CSV (assuming semicolon separated)
            df = pd.read_csv(csv_file, sep=';')
            
            # Extract label from filename or metadata
            # Format: disease_label_filename.csv or use a column if available
            filename = os.path.basename(csv_file)
            label = None
            
            # Try to extract label from filename
            for disease in config.DISEASE_LABELS:
                if disease.lower() in filename.lower():
                    label = disease
                    break
            
            # If no label found, check for 'disease' or 'label' column
            if label is None:
                if 'disease' in df.columns:
                    label = df['disease'].iloc[0]
                elif 'label' in df.columns:
                    label = df['label'].iloc[0]
                else:
                    # Default to "None" if no label found
                    label = "None"
            
            # Remove non-numeric columns
            ignore_cols = {"X1", "X2", "AD0", "AD1", "event", "disease", "label"}
            df = df.drop(columns=[c for c in df.columns if c in ignore_cols], errors="ignore")
            df = df.select_dtypes(include=[np.number])
            
            if df.empty:
                print(f"Warning: {csv_file} has no numeric data. Skipping.")
                continue
            
            # Convert to numpy array
            data = df.values
            
            # Preprocess
            data = preprocess_eeg_signal(
                data,
                remove_artifacts=config.REMOVE_ARTIFACTS,
                normalize=config.NORMALIZE
            )
            
            # Prepare sequences
            sequences = prepare_sequences(
                data,
                sequence_length=config.SEQUENCE_LENGTH,
                segment_length=config.SEGMENT_SAMPLES
            )
            
            # Add to lists
            for seq in sequences:
                X_list.append(seq)
                y_list.append(label)
            
            print(f"Processed {csv_file}: {len(sequences)} sequences, label: {label}")
            
        except Exception as e:
            print(f"Error processing {csv_file}: {e}")
            continue
    
    if len(X_list) == 0:
        raise ValueError("No valid data could be loaded. Please check your data files.")
    
    X = np.array(X_list)
    y = np.array(y_list)
    
    # Encode labels
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)
    y_categorical = to_categorical(y_encoded, num_classes=config.NUM_CLASSES)
    
    print(f"\nData summary:")
    print(f"  Total sequences: {len(X)}")
    print(f"  Sequence shape: {X.shape[1:]}")
    print(f"  Classes: {label_encoder.classes_}")
    print(f"  Class distribution: {np.bincount(y_encoded)}")
    
    return X, y_categorical, label_encoder


def train_model(X_train, y_train, X_val, y_val, model_path=config.MODEL_PATH):
    """
    Train the CNN-LSTM model
    
    Args:
        X_train: training sequences
        y_train: training labels
        X_val: validation sequences
        y_val: validation labels
        model_path: path to save the model
    """
    # Get input shape
    input_shape = X_train.shape[1:]
    
    print(f"\nBuilding model with input shape: {input_shape}")
    
    # Create model
    model = get_model(input_shape=input_shape, num_classes=config.NUM_CLASSES)
    
    # Print model summary
    model.summary()
    
    # Callbacks
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True,
            verbose=1
        ),
        keras.callbacks.ModelCheckpoint(
            model_path,
            monitor='val_loss',
            save_best_only=True,
            verbose=1
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-7,
            verbose=1
        )
    ]
    
    # Train
    print("\nStarting training...")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        batch_size=config.BATCH_SIZE,
        epochs=config.EPOCHS,
        callbacks=callbacks,
        verbose=1
    )
    
    print(f"\nTraining completed. Model saved to {model_path}")
    
    return model, history


def main():
    """Main training function"""
    print("=" * 60)
    print("EEG CNN-LSTM Model Training")
    print("=" * 60)
    
    # Load data
    data_dir = config.RAW_DATA_DIR
    
    # Check if data directory exists
    if not os.path.exists(data_dir):
        print(f"Data directory not found: {data_dir}")
        print("Please create the directory and add your EEG CSV files.")
        print("\nFor testing, you can create synthetic data:")
        print("  - Create CSV files with numeric EEG channel data")
        print("  - Include disease label in filename or 'disease' column")
        print("  - Supported diseases: Diabetes, Hypertension, Epilepsy, Anxiety, Depression, None")
        return
    
    try:
        X, y, label_encoder = load_and_prepare_data(data_dir)
    except Exception as e:
        print(f"Error loading data: {e}")
        return
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y.argmax(axis=1)
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.2, random_state=42, stratify=y_train.argmax(axis=1)
    )
    
    print(f"\nTrain set: {X_train.shape[0]} samples")
    print(f"Validation set: {X_val.shape[0]} samples")
    print(f"Test set: {X_test.shape[0]} samples")
    
    # Train model
    model, history = train_model(X_train, y_train, X_val, y_val)
    
    # Evaluate on test set
    print("\nEvaluating on test set...")
    test_loss, test_acc, test_topk = model.evaluate(X_test, y_test, verbose=1)
    print(f"Test accuracy: {test_acc:.4f}")
    print(f"Test top-k accuracy: {test_topk:.4f}")
    
    print("\nTraining complete!")


if __name__ == "__main__":
    main()

