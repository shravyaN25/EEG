"""
Generate training data with emotion/condition labels for ML model
"""
import numpy as np
import pandas as pd
import os

# Set random seed for reproducibility
np.random.seed(42)

# Emotion/Condition labels (matching the dashboard)
CONDITIONS = [
    "Deep sleep / unconscious",      # Delta dominant
    "Relaxed / drowsy",              # Theta dominant
    "Calm / relaxed but awake",      # Alpha dominant
    "Alert / focused / anxious",     # Beta dominant
    "Cognitive processing / memory"    # Gamma dominant
]

# Disease labels
DISEASES = ["Diabetes", "Hypertension", "Epilepsy", "Anxiety", "Depression", "None"]

# Parameters
samples_per_class = 20  # Number of samples per emotion class
n_samples_per_file = 5000  # Samples per file (20 seconds at 250 Hz)
sampling_rate = 250

# Standard 10-20 EEG channel names
channels = ['Fp1', 'Fp2', 'F3', 'F4', 'C3', 'C4', 'P3', 'P4', 'O1', 'O2', 
            'F7', 'F8', 'T3', 'T4', 'T5', 'T6', 'Fz', 'Cz', 'Pz']

def generate_eeg_signal(emotion_type, n_samples, sampling_rate):
    """
    Generate EEG signal based on emotion/condition type
    
    Emotion types:
    0: Deep sleep (Delta: 0.5-4 Hz dominant)
    1: Relaxed/drowsy (Theta: 4-8 Hz dominant)
    2: Calm/awake (Alpha: 8-13 Hz dominant)
    3: Alert/focused (Beta: 13-30 Hz dominant)
    4: Cognitive processing (Gamma: 30-100 Hz dominant)
    """
    time = np.arange(n_samples) / sampling_rate
    
    # Base noise
    signal_base = np.random.randn(n_samples) * 2
    
    # Generate signals based on emotion type
    if emotion_type == 0:  # Deep sleep - Delta dominant
        delta = 8 * np.sin(2 * np.pi * time * 2)  # 2 Hz
        theta = 2 * np.sin(2 * np.pi * time * 6)
        alpha = 1 * np.sin(2 * np.pi * time * 10)
        beta = 0.5 * np.sin(2 * np.pi * time * 20)
        gamma = 0.3 * np.sin(2 * np.pi * time * 40)
        signal = signal_base + delta + 0.5*theta + 0.2*alpha + 0.1*beta + 0.05*gamma
        
    elif emotion_type == 1:  # Relaxed/drowsy - Theta dominant
        delta = 2 * np.sin(2 * np.pi * time * 2)
        theta = 7 * np.sin(2 * np.pi * time * 6)  # 6 Hz
        alpha = 3 * np.sin(2 * np.pi * time * 10)
        beta = 1 * np.sin(2 * np.pi * time * 20)
        gamma = 0.5 * np.sin(2 * np.pi * time * 40)
        signal = signal_base + 0.3*delta + theta + 0.4*alpha + 0.2*beta + 0.1*gamma
        
    elif emotion_type == 2:  # Calm/awake - Alpha dominant
        delta = 1 * np.sin(2 * np.pi * time * 2)
        theta = 2 * np.sin(2 * np.pi * time * 6)
        alpha = 8 * np.sin(2 * np.pi * time * 10)  # 10 Hz
        beta = 3 * np.sin(2 * np.pi * time * 20)
        gamma = 1 * np.sin(2 * np.pi * time * 40)
        signal = signal_base + 0.1*delta + 0.3*theta + alpha + 0.4*beta + 0.2*gamma
        
    elif emotion_type == 3:  # Alert/focused - Beta dominant
        delta = 0.5 * np.sin(2 * np.pi * time * 2)
        theta = 1 * np.sin(2 * np.pi * time * 6)
        alpha = 2 * np.sin(2 * np.pi * time * 10)
        beta = 9 * np.sin(2 * np.pi * time * 20)  # 20 Hz
        gamma = 4 * np.sin(2 * np.pi * time * 40)
        signal = signal_base + 0.05*delta + 0.1*theta + 0.2*alpha + beta + 0.5*gamma
        
    else:  # Cognitive processing - Gamma dominant
        delta = 0.3 * np.sin(2 * np.pi * time * 2)
        theta = 0.5 * np.sin(2 * np.pi * time * 6)
        alpha = 1 * np.sin(2 * np.pi * time * 10)
        beta = 3 * np.sin(2 * np.pi * time * 20)
        gamma = 10 * np.sin(2 * np.pi * time * 40)  # 40 Hz
        signal = signal_base + 0.02*delta + 0.05*theta + 0.1*alpha + 0.3*beta + gamma
    
    # Add some artifacts occasionally
    artifact_indices = np.random.choice(n_samples, size=20, replace=False)
    signal[artifact_indices] += np.random.uniform(-15, 15, size=20)
    
    return signal

def create_training_file(emotion_idx, disease_idx, file_idx, output_dir):
    """Create a single training CSV file"""
    n_samples = n_samples_per_file
    
    # Generate data for all channels
    data = {}
    for ch in channels:
        # Each channel has slightly different characteristics
        channel_offset = np.random.uniform(-10, 10)
        signal = generate_eeg_signal(emotion_idx, n_samples, sampling_rate)
        signal += channel_offset
        data[ch] = signal
    
    # Add event column (mostly zeros, some markers)
    data['event'] = np.zeros(n_samples, dtype=int)
    marker_positions = np.random.choice(n_samples, size=3, replace=False)
    data['event'][marker_positions] = np.random.randint(1, 3, size=3)
    
    # Create DataFrame
    df = pd.DataFrame(data)
    
    # Create filename with emotion and disease labels
    emotion_name = CONDITIONS[emotion_idx].split('/')[0].strip().lower().replace(' ', '_')
    disease_name = DISEASES[disease_idx].lower()
    filename = f"{emotion_name}_{disease_name}_{file_idx:03d}.csv"
    
    filepath = os.path.join(output_dir, filename)
    df.to_csv(filepath, sep=';', index=False)
    
    return filepath

def main():
    """Generate training dataset"""
    output_dir = "data/raw"
    os.makedirs(output_dir, exist_ok=True)
    
    print("Generating training data...")
    print(f"Output directory: {output_dir}")
    print(f"Samples per class: {samples_per_class}")
    print(f"Samples per file: {n_samples_per_file}")
    print()
    
    files_created = []
    
    # Generate files for each emotion/condition
    for emotion_idx, emotion in enumerate(CONDITIONS):
        print(f"Generating {samples_per_class} files for: {emotion}")
        for file_idx in range(samples_per_class):
            # Randomly assign disease (some correlation with emotion)
            if emotion_idx == 3:  # Alert/focused -> more likely Anxiety
                disease_idx = np.random.choice([3, 5], p=[0.6, 0.4])  # Anxiety or None
            elif emotion_idx == 1:  # Relaxed -> more likely Depression
                disease_idx = np.random.choice([4, 5], p=[0.5, 0.5])  # Depression or None
            else:
                disease_idx = np.random.randint(0, len(DISEASES))
            
            filepath = create_training_file(emotion_idx, disease_idx, file_idx, output_dir)
            files_created.append(filepath)
    
    print()
    print(f"Successfully created {len(files_created)} training files!")
    print(f"Files saved in: {os.path.abspath(output_dir)}")
    print()
    print("File naming format: <emotion>_<disease>_<index>.csv")
    print("Example: calm_relaxed_but_awake_none_001.csv")
    print()
    print("You can now train the model using: python ml/train.py")

if __name__ == "__main__":
    main()

