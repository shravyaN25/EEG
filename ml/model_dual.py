"""
Dual-output CNN-LSTM model for EEG classification
Predicts both disease and emotion/condition
"""
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


def build_dual_output_model(input_shape, num_disease_classes=config.NUM_CLASSES, num_emotion_classes=5):
    """
    Build CNN-LSTM model with dual outputs for disease and emotion prediction
    
    Args:
        input_shape: (sequence_length, segment_length, num_channels)
        num_disease_classes: number of disease classes
        num_emotion_classes: number of emotion/condition classes
    
    Returns:
        Compiled Keras model with dual outputs
    """
    inputs = keras.Input(shape=input_shape)
    
    # TimeDistributed CNN layers
    x = layers.TimeDistributed(
        layers.Conv1D(
            filters=config.CNN_FILTERS[0],
            kernel_size=config.CNN_KERNEL_SIZE,
            padding='same',
            activation='relu'
        )
    )(inputs)
    x = layers.TimeDistributed(layers.BatchNormalization())(x)
    x = layers.TimeDistributed(layers.MaxPooling1D(pool_size=2))(x)
    x = layers.TimeDistributed(layers.Dropout(config.DROPOUT_RATE))(x)
    
    x = layers.TimeDistributed(
        layers.Conv1D(
            filters=config.CNN_FILTERS[1],
            kernel_size=config.CNN_KERNEL_SIZE,
            padding='same',
            activation='relu'
        )
    )(x)
    x = layers.TimeDistributed(layers.BatchNormalization())(x)
    x = layers.TimeDistributed(layers.MaxPooling1D(pool_size=2))(x)
    x = layers.TimeDistributed(layers.Dropout(config.DROPOUT_RATE))(x)
    
    x = layers.TimeDistributed(
        layers.Conv1D(
            filters=config.CNN_FILTERS[2],
            kernel_size=config.CNN_KERNEL_SIZE,
            padding='same',
            activation='relu'
        )
    )(x)
    x = layers.TimeDistributed(layers.BatchNormalization())(x)
    x = layers.TimeDistributed(layers.GlobalAveragePooling1D())(x)
    
    # LSTM layers
    x = layers.LSTM(
        units=config.LSTM_UNITS,
        return_sequences=True,
        dropout=config.DROPOUT_RATE,
        recurrent_dropout=config.DROPOUT_RATE
    )(x)
    
    x = layers.LSTM(
        units=config.LSTM_UNITS // 2,
        return_sequences=False,
        dropout=config.DROPOUT_RATE,
        recurrent_dropout=config.DROPOUT_RATE
    )(x)
    
    # Shared dense layers
    shared = layers.Dense(256, activation='relu')(x)
    shared = layers.BatchNormalization()(shared)
    shared = layers.Dropout(config.DROPOUT_RATE)(shared)
    
    shared = layers.Dense(128, activation='relu')(shared)
    shared = layers.BatchNormalization()(shared)
    shared = layers.Dropout(config.DROPOUT_RATE)(shared)
    
    # Disease output branch
    disease_branch = layers.Dense(64, activation='relu')(shared)
    disease_branch = layers.Dropout(config.DROPOUT_RATE)(disease_branch)
    disease_output = layers.Dense(num_disease_classes, activation='softmax', name='disease')(disease_branch)
    
    # Emotion output branch
    emotion_branch = layers.Dense(64, activation='relu')(shared)
    emotion_branch = layers.Dropout(config.DROPOUT_RATE)(emotion_branch)
    emotion_output = layers.Dense(num_emotion_classes, activation='softmax', name='emotion')(emotion_branch)
    
    # Create model with dual outputs
    model = keras.Model(
        inputs=inputs,
        outputs=[disease_output, emotion_output],
        name='EEG_CNN_LSTM_Dual'
    )
    
    return model


def compile_dual_model(model, learning_rate=config.LEARNING_RATE):
    """Compile the dual-output model"""
    optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
    model.compile(
        optimizer=optimizer,
        loss={
            'disease': 'categorical_crossentropy',
            'emotion': 'categorical_crossentropy'
        },
        loss_weights={
            'disease': 1.0,
            'emotion': 1.0
        },
        metrics={
            'disease': ['accuracy', 'top_k_categorical_accuracy'],
            'emotion': ['accuracy', 'top_k_categorical_accuracy']
        }
    )
    return model


def get_dual_model(input_shape=None, load_weights=False, model_path=config.MODEL_PATH):
    """
    Get or create the dual-output model
    
    Args:
        input_shape: shape of input data
        load_weights: whether to load pre-trained weights
        model_path: path to model file
    
    Returns:
        Compiled model with dual outputs
    """
    if input_shape is None:
        input_shape = (
            config.SEQUENCE_LENGTH,
            config.SEGMENT_SAMPLES,
            config.NUM_CHANNELS
        )
    
    model = build_dual_output_model(
        input_shape,
        num_disease_classes=config.NUM_CLASSES,
        num_emotion_classes=len(config.EMOTION_LABELS)
    )
    model = compile_dual_model(model)
    
    if load_weights:
        try:
            model.load_weights(model_path)
            print(f"Loaded weights from {model_path}")
        except Exception as e:
            print(f"Could not load weights: {e}")
            print("Using randomly initialized weights")
    
    return model

