"""
Training script for dual-output EEG CNN-LSTM model (disease + emotion)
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
from ml.model_dual import get_dual_model
from processing.signal_processing import preprocess_eeg_signal
from processing.features import prepare_sequences


def load_and_prepare_data(data_dir, csv_files=None):
    """
    Load and prepare EEG data for training with dual labels
    
    Returns:
        X: sequences
        y_disease: disease labels (categorical)
        y_emotion: emotion labels (categorical)
        disease_encoder: LabelEncoder for diseases
        emotion_encoder: LabelEncoder for emotions
    """
    if csv_files is None:
        csv_files = []
        for root, dirs, files in os.walk(data_dir):
            for file in files:
                if file.endswith('.csv'):
                    csv_files.append(os.path.join(root, file))
    
    if len(csv_files) == 0:
        raise ValueError("No CSV files found. Please provide EEG data files.")
    
    X_list = []
    y_disease_list = []
    y_emotion_list = []
    
    print(f"Loading {len(csv_files)} files...")
    
    for csv_file in csv_files:
        try:
            df = pd.read_csv(csv_file, sep=';')
            filename = os.path.basename(csv_file).lower()
            
            # Extract disease label from filename
            disease_label = None
            for disease in config.DISEASE_LABELS:
                if disease.lower() in filename:
                    disease_label = disease
                    break
            if disease_label is None:
                disease_label = "None"
            
            # Extract emotion label from filename
            emotion_label = None
            for emotion in config.EMOTION_LABELS:
                # Check for key words in emotion labels
                emotion_keywords = emotion.lower().split('/')[0].strip().split()
                if any(keyword in filename for keyword in emotion_keywords):
                    emotion_label = emotion
                    break
            
            # Fallback: try to match emotion patterns
            if emotion_label is None:
                if 'deep' in filename or 'sleep' in filename or 'unconscious' in filename:
                    emotion_label = config.EMOTION_LABELS[0]
                elif 'relaxed' in filename or 'drowsy' in filename:
                    emotion_label = config.EMOTION_LABELS[1]
                elif 'calm' in filename or 'awake' in filename:
                    emotion_label = config.EMOTION_LABELS[2]
                elif 'alert' in filename or 'focused' in filename or 'anxious' in filename:
                    emotion_label = config.EMOTION_LABELS[3]
                elif 'cognitive' in filename or 'memory' in filename or 'processing' in filename:
                    emotion_label = config.EMOTION_LABELS[4]
                else:
                    emotion_label = config.EMOTION_LABELS[2]  # Default to calm/awake
            
            # Remove non-numeric columns
            ignore_cols = {"X1", "X2", "AD0", "AD1", "event", "disease", "label"}
            df_clean = df.drop(columns=[c for c in df.columns if c in ignore_cols], errors="ignore")
            df_clean = df_clean.select_dtypes(include=[np.number])
            
            if df_clean.empty:
                print(f"Warning: {csv_file} has no numeric data. Skipping.")
                continue
            
            # Convert to numpy array
            data = df_clean.values
            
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
                y_disease_list.append(disease_label)
                y_emotion_list.append(emotion_label)
            
            print(f"Processed {os.path.basename(csv_file)}: {len(sequences)} sequences")
            print(f"  Disease: {disease_label}, Emotion: {emotion_label}")
            
        except Exception as e:
            print(f"Error processing {csv_file}: {e}")
            continue
    
    if len(X_list) == 0:
        raise ValueError("No valid data could be loaded.")
    
    X = np.array(X_list)
    
    # Encode labels
    disease_encoder = LabelEncoder()
    emotion_encoder = LabelEncoder()
    
    y_disease_encoded = disease_encoder.fit_transform(y_disease_list)
    y_emotion_encoded = emotion_encoder.fit_transform(y_emotion_list)
    
    y_disease_categorical = to_categorical(y_disease_encoded, num_classes=config.NUM_CLASSES)
    y_emotion_categorical = to_categorical(y_emotion_encoded, num_classes=len(config.EMOTION_LABELS))
    
    print(f"\nData summary:")
    print(f"  Total sequences: {len(X)}")
    print(f"  Sequence shape: {X.shape[1:]}")
    print(f"  Disease classes: {disease_encoder.classes_}")
    print(f"  Disease distribution: {np.bincount(y_disease_encoded)}")
    print(f"  Emotion classes: {emotion_encoder.classes_}")
    print(f"  Emotion distribution: {np.bincount(y_emotion_encoded)}")
    
    return X, y_disease_categorical, y_emotion_categorical, disease_encoder, emotion_encoder


def train_model(X_train, y_disease_train, y_emotion_train, 
                X_val, y_disease_val, y_emotion_val, 
                model_path=config.MODEL_PATH):
    """Train the dual-output CNN-LSTM model"""
    input_shape = X_train.shape[1:]
    
    print(f"\nBuilding dual-output model with input shape: {input_shape}")
    
    # Create model
    model = get_dual_model(input_shape=input_shape)
    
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
        X_train,
        {'disease': y_disease_train, 'emotion': y_emotion_train},
        validation_data=(
            X_val,
            {'disease': y_disease_val, 'emotion': y_emotion_val}
        ),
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
    print("EEG CNN-LSTM Dual-Output Model Training")
    print("(Disease + Emotion/Condition Prediction)")
    print("=" * 60)
    
    data_dir = config.RAW_DATA_DIR
    
    if not os.path.exists(data_dir):
        print(f"Data directory not found: {data_dir}")
        print("Please create the directory and add your EEG CSV files.")
        print("\nYou can generate sample training data using:")
        print("  python generate_training_data.py")
        return
    
    try:
        X, y_disease, y_emotion, disease_encoder, emotion_encoder = load_and_prepare_data(data_dir)
    except Exception as e:
        print(f"Error loading data: {e}")
        return
    
    # Split data (use same indices for both disease and emotion)
    indices = np.arange(len(X))
    train_idx, test_idx = train_test_split(
        indices, test_size=0.2, random_state=42, stratify=y_disease.argmax(axis=1)
    )
    train_idx, val_idx = train_test_split(
        train_idx, test_size=0.2, random_state=42, stratify=y_disease[train_idx].argmax(axis=1)
    )
    
    X_train, X_val, X_test = X[train_idx], X[val_idx], X[test_idx]
    y_d_train, y_d_val, y_d_test = y_disease[train_idx], y_disease[val_idx], y_disease[test_idx]
    y_e_train, y_e_val, y_e_test = y_emotion[train_idx], y_emotion[val_idx], y_emotion[test_idx]
    
    print(f"\nTrain set: {X_train.shape[0]} samples")
    print(f"Validation set: {X_val.shape[0]} samples")
    print(f"Test set: {X_test.shape[0]} samples")
    
    # Train model
    model, history = train_model(
        X_train, y_d_train, y_e_train,
        X_val, y_d_val, y_e_val
    )
    
    # Evaluate on test set
    print("\nEvaluating on test set...")
    results = model.evaluate(
        X_test,
        {'disease': y_d_test, 'emotion': y_e_test},
        verbose=1
    )
    
    print("\n" + "=" * 60)
    print("Test Results:")
    print("=" * 60)
    print(f"Disease Accuracy: {results[3]:.4f}")
    print(f"Emotion Accuracy: {results[6]:.4f}")
    print("=" * 60)
    
    print("\nTraining complete!")


if __name__ == "__main__":
    main()

