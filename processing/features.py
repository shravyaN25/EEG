"""
Feature extraction for EEG data
"""
import numpy as np
from scipy.stats import skew, kurtosis
from scipy.signal import find_peaks
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from processing.signal_processing import extract_band_power, compute_fft_features
import config


def extract_statistical_features(signal):
    """Extract statistical features from signal"""
    features = {
        'mean': np.mean(signal),
        'std': np.std(signal),
        'var': np.var(signal),
        'skewness': skew(signal),
        'kurtosis': kurtosis(signal),
        'min': np.min(signal),
        'max': np.max(signal),
        'range': np.max(signal) - np.min(signal),
        'median': np.median(signal),
        'q25': np.percentile(signal, 25),
        'q75': np.percentile(signal, 75),
        'iqr': np.percentile(signal, 75) - np.percentile(signal, 25),
    }
    return np.array(list(features.values()))


def extract_frequency_features(signal, fs=config.SAMPLING_RATE):
    """Extract frequency domain features"""
    # FFT-based features
    fft_features = compute_fft_features(signal, fs)
    
    # Additional frequency features
    from scipy.fft import fft, fftfreq
    N = len(signal)
    fft_vals = np.abs(fft(signal))[:N // 2]
    freqs = fftfreq(N, 1 / fs)[:N // 2]
    
    # Dominant frequency
    dominant_freq_idx = np.argmax(fft_vals)
    dominant_freq = freqs[dominant_freq_idx]
    
    # Spectral centroid
    spectral_centroid = np.sum(freqs * fft_vals) / (np.sum(fft_vals) + 1e-10)
    
    # Spectral rolloff (frequency below which 85% of energy is contained)
    cumsum_energy = np.cumsum(fft_vals)
    total_energy = cumsum_energy[-1]
    rolloff_idx = np.where(cumsum_energy >= 0.85 * total_energy)[0]
    spectral_rolloff = freqs[rolloff_idx[0]] if len(rolloff_idx) > 0 else 0
    
    # Spectral flux (rate of change of spectrum)
    spectral_flux = np.sum(np.diff(fft_vals) ** 2) / len(fft_vals)
    
    return np.concatenate([
        fft_features,
        [dominant_freq, spectral_centroid, spectral_rolloff, spectral_flux]
    ])


def extract_time_domain_features(signal):
    """Extract time domain features"""
    # Zero crossing rate
    zero_crossings = np.where(np.diff(np.signbit(signal)))[0]
    zcr = len(zero_crossings) / len(signal)
    
    # Peak count
    peaks, _ = find_peaks(np.abs(signal), height=np.std(signal))
    peak_count = len(peaks)
    
    # Hjorth parameters
    first_diff = np.diff(signal)
    second_diff = np.diff(first_diff)
    
    activity = np.var(signal)
    mobility = np.sqrt(np.var(first_diff) / (activity + 1e-10))
    complexity = np.sqrt(np.var(second_diff) / (np.var(first_diff) + 1e-10)) / (mobility + 1e-10)
    
    # Root mean square
    rms = np.sqrt(np.mean(signal ** 2))
    
    # Mean absolute deviation
    mad = np.mean(np.abs(signal - np.mean(signal)))
    
    return np.array([zcr, peak_count, activity, mobility, complexity, rms, mad])


def extract_all_features(signal, fs=config.SAMPLING_RATE):
    """Extract all features from a signal segment"""
    stat_features = extract_statistical_features(signal)
    freq_features = extract_frequency_features(signal, fs)
    time_features = extract_time_domain_features(signal)
    
    return np.concatenate([stat_features, freq_features, time_features])


def prepare_sequences(data, sequence_length=config.SEQUENCE_LENGTH, segment_length=config.SEGMENT_SAMPLES):
    """
    Prepare sequences of segments for LSTM input
    
    Args:
        data: numpy array of shape (samples, channels)
        sequence_length: number of segments per sequence
        segment_length: samples per segment
    
    Returns:
        sequences: numpy array of shape (n_sequences, sequence_length, segment_length, channels)
    """
    from processing.signal_processing import segment_signal
    
    n_samples, n_channels = data.shape
    sequences = []
    
    # Segment each channel
    all_segments = []
    for ch in range(n_channels):
        segments = segment_signal(data[:, ch], segment_length=segment_length)
        all_segments.append(segments)
    
    # Create sequences
    min_segments = min(len(seg) for seg in all_segments)
    
    for i in range(0, min_segments - sequence_length + 1, sequence_length):
        sequence = []
        for ch in range(n_channels):
            channel_segments = all_segments[ch][i:i + sequence_length]
            sequence.append(channel_segments)
        
        # Shape: (sequence_length, segment_length, channels)
        sequence_array = np.stack(sequence, axis=-1)
        sequences.append(sequence_array)
    
    if len(sequences) == 0:
        # If not enough segments, pad
        sequence = []
        for ch in range(n_channels):
            segments = all_segments[ch]
            if len(segments) < sequence_length:
                # Pad with last segment
                padded = list(segments)
                while len(padded) < sequence_length:
                    padded.append(segments[-1] if len(segments) > 0 else np.zeros(segment_length))
                channel_segments = np.array(padded[:sequence_length])
            else:
                channel_segments = segments[:sequence_length]
            sequence.append(channel_segments)
        sequence_array = np.stack(sequence, axis=-1)
        sequences.append(sequence_array)
    
    return np.array(sequences)

