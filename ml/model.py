"""
CNN-LSTM model architecture for EEG classification
"""
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


def build_cnn_lstm_model(input_shape, num_classes=config.NUM_CLASSES):
    """
    Build CNN-LSTM model for EEG classification
    
    Args:
        input_shape: (sequence_length, segment_length, num_channels)
        num_classes: number of disease classes
    
    Returns:
        Compiled Keras model
    """
    inputs = keras.Input(shape=input_shape)
    
    # Reshape for CNN: (sequence_length, segment_length, num_channels)
    # We'll process each segment in the sequence through CNN
    
    # CNN layers for feature extraction from each segment
    # Apply CNN to each segment in the sequence
    cnn_outputs = []
    
    # Split sequence into individual segments
    segment_list = []
    for i in range(input_shape[0]):
        segment = layers.Lambda(lambda x: x[:, i, :, :])(inputs)
        segment_list.append(segment)
    
    # Process each segment through CNN
    for segment in segment_list:
        # CNN Block 1
        x = layers.Conv2D(
            filters=config.CNN_FILTERS[0],
            kernel_size=(config.CNN_KERNEL_SIZE, 1),
            padding='same',
            activation='relu'
        )(segment)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D(pool_size=(2, 1))(x)
        x = layers.Dropout(config.DROPOUT_RATE)(x)
        
        # CNN Block 2
        x = layers.Conv2D(
            filters=config.CNN_FILTERS[1],
            kernel_size=(config.CNN_KERNEL_SIZE, 1),
            padding='same',
            activation='relu'
        )(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D(pool_size=(2, 1))(x)
        x = layers.Dropout(config.DROPOUT_RATE)(x)
        
        # CNN Block 3
        x = layers.Conv2D(
            filters=config.CNN_FILTERS[2],
            kernel_size=(config.CNN_KERNEL_SIZE, 1),
            padding='same',
            activation='relu'
        )(x)
        x = layers.BatchNormalization()(x)
        x = layers.GlobalAveragePooling2D()(x)
        
        cnn_outputs.append(x)
    
    # Stack CNN outputs to form sequence for LSTM
    # Shape: (sequence_length, cnn_features)
    lstm_input = layers.Concatenate(axis=1)(cnn_outputs)
    lstm_input = layers.Reshape((input_shape[0], -1))(lstm_input)
    
    # LSTM layers for temporal modeling
    lstm_out = layers.LSTM(
        units=config.LSTM_UNITS,
        return_sequences=True,
        dropout=config.DROPOUT_RATE,
        recurrent_dropout=config.DROPOUT_RATE
    )(lstm_input)
    
    lstm_out = layers.LSTM(
        units=config.LSTM_UNITS // 2,
        return_sequences=False,
        dropout=config.DROPOUT_RATE,
        recurrent_dropout=config.DROPOUT_RATE
    )(lstm_out)
    
    # Dense layers for classification
    x = layers.Dense(256, activation='relu')(lstm_out)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(config.DROPOUT_RATE)(x)
    
    x = layers.Dense(128, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(config.DROPOUT_RATE)(x)
    
    # Output layer
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    
    model = keras.Model(inputs=inputs, outputs=outputs, name='EEG_CNN_LSTM')
    
    return model


def build_simpler_cnn_lstm_model(input_shape, num_classes=config.NUM_CLASSES):
    """
    Simpler CNN-LSTM model that processes the entire sequence at once
    This is more efficient and easier to work with
    """
    inputs = keras.Input(shape=input_shape)
    
    # Reshape: (batch, sequence_length, segment_length, channels)
    # We want to apply CNN across segment_length and channels for each time step
    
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
    
    # Dense layers
    x = layers.Dense(256, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(config.DROPOUT_RATE)(x)
    
    x = layers.Dense(128, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(config.DROPOUT_RATE)(x)
    
    # Output layer
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    
    model = keras.Model(inputs=inputs, outputs=outputs, name='EEG_CNN_LSTM_Simple')
    
    return model


def compile_model(model, learning_rate=config.LEARNING_RATE):
    """Compile the model with optimizer and loss"""
    optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
    model.compile(
        optimizer=optimizer,
        loss='categorical_crossentropy',
        metrics=['accuracy', 'top_k_categorical_accuracy']
    )
    return model


def get_model(input_shape=None, num_classes=config.NUM_CLASSES, load_weights=False, model_path=config.MODEL_PATH):
    """
    Get or create the model
    
    Args:
        input_shape: shape of input data (sequence_length, segment_length, num_channels)
        num_classes: number of classes
        load_weights: whether to load pre-trained weights
        model_path: path to model file
    
    Returns:
        Compiled model
    """
    if input_shape is None:
        # Default shape
        input_shape = (
            config.SEQUENCE_LENGTH,
            config.SEGMENT_SAMPLES,
            config.NUM_CHANNELS
        )
    
    # Use simpler model for better compatibility
    model = build_simpler_cnn_lstm_model(input_shape, num_classes)
    model = compile_model(model)
    
    if load_weights:
        try:
            model.load_weights(model_path)
            print(f"Loaded weights from {model_path}")
        except Exception as e:
            print(f"Could not load weights: {e}")
            print("Using randomly initialized weights")
    
    return model

