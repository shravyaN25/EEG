"""
Generate sample EEG dataset for testing
"""
import numpy as np
import pandas as pd

# Set random seed for reproducibility
np.random.seed(42)

# Parameters
n_samples = 10000  # 40 seconds at 250 Hz
sampling_rate = 250

# Standard 10-20 EEG channel names
channels = ['Fp1', 'Fp2', 'F3', 'F4', 'C3', 'C4', 'P3', 'P4', 'O1', 'O2', 
            'F7', 'F8', 'T3', 'T4', 'T5', 'T6', 'Fz', 'Cz', 'Pz']

# Generate data
data = {}

for ch in channels:
    # Base offset for each channel
    base = np.random.uniform(-15, 15)
    
    # Generate realistic EEG signal with:
    # - Random noise
    # - Alpha waves (8-13 Hz)
    # - Beta waves (13-30 Hz)
    # - Some artifacts
    
    time = np.arange(n_samples) / sampling_rate
    
    # Alpha band (10 Hz)
    alpha = 5 * np.sin(2 * np.pi * time * 10)
    
    # Beta band (20 Hz)
    beta = 3 * np.sin(2 * np.pi * time * 20)
    
    # Theta band (6 Hz) - smaller amplitude
    theta = 2 * np.sin(2 * np.pi * time * 6)
    
    # Random noise
    noise = np.random.randn(n_samples) * 3
    
    # Combine signals
    signal = base + noise + alpha + beta + theta
    
    # Add some occasional artifacts
    artifact_indices = np.random.choice(n_samples, size=50, replace=False)
    signal[artifact_indices] += np.random.uniform(-20, 20, size=50)
    
    data[ch] = signal

# Add event markers
data['event'] = np.zeros(n_samples, dtype=int)
data['event'][2500] = 1  # Event at 10 seconds
data['event'][5000] = 2  # Event at 20 seconds
data['event'][7500] = 1  # Event at 30 seconds

# Create DataFrame
df = pd.DataFrame(data)

# Save to CSV with semicolon separator
df.to_csv('sample_eeg_data.csv', sep=';', index=False)

print("Created sample_eeg_data.csv")
print(f"   - Rows: {len(df):,}")
print(f"   - Columns: {len(df.columns)}")
print(f"   - Duration: {n_samples / sampling_rate:.1f} seconds")
print(f"   - Sampling rate: {sampling_rate} Hz")
file_path = __file__.replace('generate_sample_data.py', 'sample_eeg_data.csv')
print(f"\nFile location: {file_path}")
print("\nYou can now upload this file to the Streamlit dashboard!")

