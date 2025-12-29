"""
Prediction script for EEG CNN-LSTM model
"""
import os
import numpy as np
import pandas as pd
import sys

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from ml.model import get_model
from processing.signal_processing import preprocess_eeg_signal
from processing.features import prepare_sequences


class EEGPredictor:
    """Class for making EEG predictions"""
    
    def __init__(self, model_path=config.MODEL_PATH):
        """
        Initialize predictor
        
        Args:
            model_path: path to trained model
        """
        self.model_path = model_path
        self.model = None
        self.load_model()
    
    def load_model(self):
        """Load the trained model"""
        try:
            # Determine input shape from config
            input_shape = (
                config.SEQUENCE_LENGTH,
                config.SEGMENT_SAMPLES,
                config.NUM_CHANNELS
            )
            
            self.model = get_model(
                input_shape=input_shape,
                num_classes=config.NUM_CLASSES,
                load_weights=True,
                model_path=self.model_path
            )
            print(f"Model loaded from {self.model_path}")
        except Exception as e:
            print(f"Warning: Could not load model: {e}")
            print("Using randomly initialized model (predictions will not be accurate)")
            input_shape = (
                config.SEQUENCE_LENGTH,
                config.SEGMENT_SAMPLES,
                config.NUM_CHANNELS
            )
            self.model = get_model(input_shape=input_shape, num_classes=config.NUM_CLASSES)
    
    def detect_emotion_from_bands(self, df, sampling_rate=config.SAMPLING_RATE):
        """
        Detect emotion based on frequency band analysis
        
        Args:
            df: pandas DataFrame with EEG channel data
            sampling_rate: sampling rate in Hz
        
        Returns:
            emotion: detected emotion string
            emotion_confidence: confidence score
        """
        from scipy.fft import fft, fftfreq
        from scipy.signal import welch
        import numpy as np
        
        # Get frequency bands
        bands = config.FREQUENCY_BANDS
        emotions_map = {
            "Delta": "Deep sleep / unconscious",
            "Theta": "Relaxed / drowsy",
            "Alpha": "Calm / relaxed but awake",
            "Beta": "Alert / focused / anxious",
            "Gamma": "Cognitive processing / memory"
        }
        
        # Calculate band powers for all channels
        band_powers = {band: [] for band in bands.keys()}
        
        for col in df.columns:
            if col in ['event', 'disease', 'emotion']:
                continue
            signal = df[col].values
            if len(signal) < 256:
                continue
            
            # Use Welch's method for better frequency resolution
            freqs, psd = welch(signal, sampling_rate, nperseg=min(256, len(signal)))
            
            for band_name, (low, high) in bands.items():
                idx_band = np.logical_and(freqs >= low, freqs <= high)
                if np.any(idx_band):
                    band_power = np.trapz(psd[idx_band], freqs[idx_band])
                else:
                    band_power = 0.0
                band_powers[band_name].append(band_power)
        
        # Average band powers across channels
        avg_powers = {band: np.mean(powers) if powers else 0.0 
                     for band, powers in band_powers.items()}
        
        # Normalize to get relative power
        total_power = sum(avg_powers.values())
        if total_power > 0:
            relative_powers = {band: power / total_power 
                             for band, power in avg_powers.items()}
        else:
            relative_powers = {band: 0.2 for band in bands.keys()}
        
        # Find dominant band
        dominant_band = max(relative_powers, key=relative_powers.get)
        emotion = emotions_map.get(dominant_band, "Calm / relaxed but awake")
        confidence = relative_powers[dominant_band]
        
        return {
            'emotion': emotion,
            'confidence': float(confidence),
            'band_powers': relative_powers,
            'dominant_band': dominant_band
        }

    def predict_from_dataframe(self, df, sampling_rate=config.SAMPLING_RATE):
        """
        Predict disease from EEG dataframe and detect emotion
        
        Args:
            df: pandas DataFrame with EEG channel data
            sampling_rate: sampling rate in Hz
        
        Returns:
            predictions: dictionary with predictions, probabilities, and emotions
        """
        # Remove non-numeric columns
        ignore_cols = {"X1", "X2", "AD0", "AD1", "event"}
        df_clean = df.drop(columns=[c for c in df.columns if c in ignore_cols], errors="ignore")
        df_clean = df_clean.select_dtypes(include=[np.number])
        
        if df_clean.empty:
            raise ValueError("DataFrame must contain numeric EEG channel data")
        
        # Get number of channels
        n_channels = df_clean.shape[1]
        
        # Adjust if number of channels doesn't match model
        if n_channels != config.NUM_CHANNELS:
            print(f"Warning: Number of channels ({n_channels}) doesn't match model ({config.NUM_CHANNELS})")
            print("Using first N channels or padding as needed")
            
            if n_channels > config.NUM_CHANNELS:
                df_clean = df_clean.iloc[:, :config.NUM_CHANNELS]
            else:
                # Pad with zeros
                for i in range(n_channels, config.NUM_CHANNELS):
                    df_clean[f'Channel_{i}'] = 0.0
        
        # Convert to numpy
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
        
        if len(sequences) == 0:
            raise ValueError("Could not create sequences from data")
        
        # Use first sequence (or average multiple sequences)
        if len(sequences) > 1:
            # Average predictions from all sequences
            predictions = self.model.predict(sequences, verbose=0)
            avg_prediction = np.mean(predictions, axis=0)
        else:
            predictions = self.model.predict(sequences, verbose=0)
            avg_prediction = predictions[0]
        
        # Get top predictions
        top_indices = np.argsort(avg_prediction)[::-1]
        
        # Detect emotion from frequency bands
        emotion_result = self.detect_emotion_from_bands(df_clean, sampling_rate)
        
        results = {
            'predicted_disease': config.IDX_TO_DISEASE[top_indices[0]],
            'confidence': float(avg_prediction[top_indices[0]]),
            'all_predictions': {
                config.IDX_TO_DISEASE[i]: float(avg_prediction[i])
                for i in range(len(avg_prediction))
            },
            'top_3': [
                {
                    'disease': config.IDX_TO_DISEASE[top_indices[i]],
                    'probability': float(avg_prediction[top_indices[i]])
                }
                for i in range(min(3, len(top_indices)))
            ],
            'emotion': emotion_result['emotion'],
            'emotion_confidence': emotion_result['confidence'],
            'emotion_band_powers': emotion_result['band_powers'],
            'dominant_band': emotion_result['dominant_band']
        }
        
        return results
    
    def predict_from_csv(self, csv_path, sep=';', sampling_rate=config.SAMPLING_RATE):
        """
        Predict disease from CSV file
        
        Args:
            csv_path: path to CSV file
            sep: CSV separator
            sampling_rate: sampling rate in Hz
        
        Returns:
            predictions: dictionary with predictions and probabilities
        """
        df = pd.read_csv(csv_path, sep=sep)
        return self.predict_from_dataframe(df, sampling_rate)


def predict_eeg(df, model_path=config.MODEL_PATH, sampling_rate=config.SAMPLING_RATE):
    """
    Convenience function for making predictions
    
    Args:
        df: pandas DataFrame with EEG data
        model_path: path to model
        sampling_rate: sampling rate
    
    Returns:
        predictions dictionary
    """
    predictor = EEGPredictor(model_path=model_path)
    return predictor.predict_from_dataframe(df, sampling_rate)


if __name__ == "__main__":
    # Example usage
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python predict.py <csv_file>")
        sys.exit(1)
    
    csv_file = sys.argv[1]
    predictor = EEGPredictor()
    results = predictor.predict_from_csv(csv_file)
    
    print("\n" + "=" * 60)
    print("EEG Disease Prediction Results")
    print("=" * 60)
    print(f"Predicted Disease: {results['predicted_disease']}")
    print(f"Confidence: {results['confidence']:.2%}")
    print("\nTop 3 Predictions:")
    for i, pred in enumerate(results['top_3'], 1):
        print(f"  {i}. {pred['disease']}: {pred['probability']:.2%}")
    print("\nAll Predictions:")
    for disease, prob in sorted(results['all_predictions'].items(), key=lambda x: x[1], reverse=True):
        print(f"  {disease}: {prob:.2%}")

