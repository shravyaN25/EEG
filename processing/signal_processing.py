"""
Signal processing utilities for EEG data
"""
import numpy as np
from scipy.signal import butter, filtfilt, welch
from scipy.fft import fft, fftfreq
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


def butter_bandpass(lowcut, highcut, fs, order=config.BUTTER_ORDER):
    """Design a Butterworth bandpass filter"""
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    return b, a


def bandpass_filter(data, lowcut, highcut, fs, order=config.BUTTER_ORDER):
    """Apply bandpass filter to data"""
    if len(data) < (order * 3):
        return np.zeros_like(data)
    b, a = butter_bandpass(lowcut, highcut, fs, order=order)
    return filtfilt(b, a, data)


def notch_filter(data, notch_freq=50, fs=config.SAMPLING_RATE, quality_factor=30):
    """Apply notch filter to remove power line noise"""
    from scipy.signal import iirnotch, filtfilt
    b, a = iirnotch(notch_freq, quality_factor, fs)
    return filtfilt(b, a, data)


def remove_dc_offset(data):
    """Remove DC offset from signal"""
    return data - np.mean(data, axis=0)


def normalize_signal(data, method='zscore'):
    """Normalize signal"""
    if method == 'zscore':
        mean = np.mean(data, axis=0, keepdims=True)
        std = np.std(data, axis=0, keepdims=True)
        std = np.where(std == 0, 1, std)  # Avoid division by zero
        return (data - mean) / std
    elif method == 'minmax':
        min_val = np.min(data, axis=0, keepdims=True)
        max_val = np.max(data, axis=0, keepdims=True)
        range_val = max_val - min_val
        range_val = np.where(range_val == 0, 1, range_val)
        return (data - min_val) / range_val
    return data


def segment_signal(data, segment_length=config.SEGMENT_SAMPLES, overlap=config.OVERLAP):
    """Segment signal into overlapping windows"""
    step = int(segment_length * (1 - overlap))
    segments = []
    
    for i in range(0, len(data) - segment_length + 1, step):
        segments.append(data[i:i + segment_length])
    
    if len(segments) == 0:
        # If signal is too short, pad it
        padded = np.pad(data, (0, segment_length - len(data)), mode='constant')
        segments.append(padded)
    
    return np.array(segments)


def extract_band_power(signal, band, fs=config.SAMPLING_RATE):
    """Extract power in a specific frequency band using Welch's method"""
    low, high = config.FREQUENCY_BANDS[band]
    freqs, psd = welch(signal, fs, nperseg=min(256, len(signal)))
    
    # Find indices of frequencies in the band
    idx_band = np.logical_and(freqs >= low, freqs <= high)
    
    # Calculate band power
    band_power = np.trapz(psd[idx_band], freqs[idx_band])
    return band_power


def compute_fft_features(signal, fs=config.SAMPLING_RATE):
    """Compute FFT features"""
    N = len(signal)
    if N == 0:
        return np.zeros(5)  # One for each frequency band
    
    fft_vals = np.abs(fft(signal))[:N // 2]
    freqs = fftfreq(N, 1 / fs)[:N // 2]
    
    # Extract power in each band
    features = []
    for band, (low, high) in config.FREQUENCY_BANDS.items():
        idx_band = np.logical_and(freqs >= low, freqs <= high)
        if np.any(idx_band):
            band_power = np.trapz(fft_vals[idx_band] ** 2, freqs[idx_band])
        else:
            band_power = 0.0
        features.append(band_power)
    
    return np.array(features)


def preprocess_eeg_signal(data, channels=None, remove_artifacts=True, normalize=True):
    """
    Preprocess EEG signal for ML model
    
    Args:
        data: numpy array of shape (samples, channels)
        channels: list of channel indices to use (None = use all)
        remove_artifacts: whether to remove artifacts
        normalize: whether to normalize
    
    Returns:
        Preprocessed data
    """
    if channels is not None:
        data = data[:, channels]
    
    # Remove DC offset
    data = remove_dc_offset(data)
    
    # Remove power line noise (50/60 Hz)
    if remove_artifacts:
        for ch in range(data.shape[1]):
            data[:, ch] = notch_filter(data[:, ch], notch_freq=50, fs=config.SAMPLING_RATE)
            # Also remove 60 Hz if needed
            data[:, ch] = notch_filter(data[:, ch], notch_freq=60, fs=config.SAMPLING_RATE)
    
    # Apply bandpass filter (0.5-100 Hz)
    for ch in range(data.shape[1]):
        data[:, ch] = bandpass_filter(data[:, ch], 0.5, 100, config.SAMPLING_RATE)
    
    # Normalize
    if normalize:
        data = normalize_signal(data, method='zscore')
    
    return data

