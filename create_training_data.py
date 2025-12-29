"""
Create training data with disease and emotion labels for ML model
"""
import numpy as np
import pandas as pd
import os

# Set random seed
np.random.seed(42)

# Configuration
n_samples_per_file = 10000  # 40 seconds at 250 Hz
sampling_rate = 250
n_files_per_disease = 10  # Create 10 files per disease for training

# Diseases
diseases = ["Diabetes", "Hypertension", "Epilepsy", "Anxiety", "Depression", "None"]

# Emotions mapped to frequency bands
emotions = {
    "Deep sleep / unconscious": {"delta": 0.6, "theta": 0.2, "alpha": 0.1, "beta": 0.05, "gamma": 0.05},
    "Relaxed / drowsy": {"delta": 0.2, "theta": 0.5, "alpha": 0.2, "beta": 0.05, "gamma": 0.05},
    "Calm / relaxed but awake": {"delta": 0.1, "theta": 0.2, "alpha": 0.5, "beta": 0.15, "gamma": 0.05},
    "Alert / focused / anxious": {"delta": 0.05, "theta": 0.1, "alpha": 0.2, "beta": 0.5, "gamma": 0.15},
    "Cognitive processing / memory": {"delta": 0.05, "theta": 0.1, "alpha": 0.15, "beta": 0.3, "gamma": 0.4}
}

# Disease-specific signal characteristics
disease_patterns = {
    "Diabetes": {"noise_level": 4, "alpha_reduction": 0.3, "beta_increase": 0.2},
    "Hypertension": {"noise_level": 5, "alpha_reduction": 0.2, "beta_increase": 0.3},
    "Epilepsy": {"noise_level": 6, "spike_probability": 0.05, "spike_amplitude": 50},
    "Anxiety": {"noise_level": 4, "beta_increase": 0.4, "gamma_increase": 0.2},
    "Depression": {"noise_level": 3, "alpha_reduction": 0.4, "theta_increase": 0.3},
    "None": {"noise_level": 3, "normal_pattern": True}
}

# Standard 10-20 EEG channels
channels = ['Fp1', 'Fp2', 'F3', 'F4', 'C3', 'C4', 'P3', 'P4', 'O1', 'O2', 
            'F7', 'F8', 'T3', 'T4', 'T5', 'T6', 'Fz', 'Cz', 'Pz']

def generate_eeg_signal(n_samples, disease, emotion, sampling_rate=250):
    """Generate synthetic EEG signal with disease and emotion characteristics"""
    time = np.arange(n_samples) / sampling_rate
    
    # Get disease pattern
    pattern = disease_patterns.get(disease, disease_patterns["None"])
    
    # Get emotion frequency distribution
    emotion_dist = emotions.get(emotion, emotions["Calm / relaxed but awake"])
    
    # Base signal for each channel
    signals = {}
    
    for ch in channels:
        # Base offset
        base = np.random.uniform(-15, 15)
        
        # Frequency components based on emotion
        delta = emotion_dist["delta"] * 8 * np.sin(2 * np.pi * time * 2)  # 2 Hz
        theta = emotion_dist["theta"] * 6 * np.sin(2 * np.pi * time * 6)  # 6 Hz
        alpha = emotion_dist["alpha"] * 5 * np.sin(2 * np.pi * time * 10)  # 10 Hz
        beta = emotion_dist["beta"] * 4 * np.sin(2 * np.pi * time * 20)  # 20 Hz
        gamma = emotion_dist["gamma"] * 3 * np.sin(2 * np.pi * time * 40)  # 40 Hz
        
        # Apply disease-specific modifications
        if disease == "Diabetes":
            alpha *= (1 - pattern["alpha_reduction"])
            beta *= (1 + pattern["beta_increase"])
        elif disease == "Hypertension":
            alpha *= (1 - pattern["alpha_reduction"])
            beta *= (1 + pattern["beta_increase"])
        elif disease == "Epilepsy":
            # Add spikes
            spike_indices = np.random.choice(n_samples, size=int(n_samples * pattern["spike_probability"]), replace=False)
            spikes = np.zeros(n_samples)
            for idx in spike_indices:
                spikes[idx] = np.random.uniform(-pattern["spike_amplitude"], pattern["spike_amplitude"])
        elif disease == "Anxiety":
            beta *= (1 + pattern["beta_increase"])
            gamma *= (1 + pattern["gamma_increase"])
        elif disease == "Depression":
            alpha *= (1 - pattern["alpha_reduction"])
            theta *= (1 + pattern["theta_increase"])
        
        # Combine components
        signal = base + delta + theta + alpha + beta + gamma
        
        # Add noise
        noise_level = pattern.get("noise_level", 3)
        signal += np.random.randn(n_samples) * noise_level
        
        # Add epilepsy spikes if applicable
        if disease == "Epilepsy":
            signal += spikes
        
        # Add occasional artifacts
        artifact_indices = np.random.choice(n_samples, size=30, replace=False)
        signal[artifact_indices] += np.random.uniform(-15, 15, size=30)
        
        signals[ch] = signal
    
    return signals

# Create data directory if it doesn't exist
data_dir = "data/raw"
os.makedirs(data_dir, exist_ok=True)

print("Creating training data files...")
print("=" * 60)

file_count = 0

# Create files for each disease
for disease in diseases:
    print(f"\nCreating files for: {disease}")
    
    # Assign emotions to diseases (some correlation)
    if disease == "Anxiety":
        emotion_list = ["Alert / focused / anxious"] * 7 + ["Cognitive processing / memory"] * 3
    elif disease == "Depression":
        emotion_list = ["Relaxed / drowsy"] * 5 + ["Deep sleep / unconscious"] * 5
    elif disease == "Epilepsy":
        emotion_list = ["Alert / focused / anxious"] * 4 + ["Calm / relaxed but awake"] * 3 + ["Relaxed / drowsy"] * 3
    else:
        emotion_list = ["Calm / relaxed but awake"] * 5 + ["Alert / focused / anxious"] * 3 + ["Relaxed / drowsy"] * 2
    
    for i in range(n_files_per_disease):
        # Select emotion
        emotion = np.random.choice(emotion_list)
        
        # Generate signal
        signals = generate_eeg_signal(n_samples_per_file, disease, emotion, sampling_rate)
        
        # Create DataFrame
        df = pd.DataFrame(signals)
        
        # Add disease and emotion columns
        df['disease'] = disease
        df['emotion'] = emotion
        df['event'] = np.zeros(n_samples_per_file, dtype=int)
        
        # Add some event markers
        event_indices = np.random.choice(n_samples_per_file, size=3, replace=False)
        df.loc[event_indices, 'event'] = np.random.randint(1, 3, size=3)
        
        # Save file
        filename = f"{disease.lower()}_patient_{i+1:02d}.csv"
        filepath = os.path.join(data_dir, filename)
        df.to_csv(filepath, sep=';', index=False)
        
        file_count += 1
        if (i + 1) % 5 == 0:
            print(f"  Created {i+1}/{n_files_per_disease} files")

print("\n" + "=" * 60)
print(f"Total files created: {file_count}")
print(f"Files per disease: {n_files_per_disease}")
print(f"Total samples: {file_count * n_samples_per_file:,}")
print(f"Data location: {os.path.abspath(data_dir)}")
print("\nTraining data ready! You can now run: python ml/train.py")

