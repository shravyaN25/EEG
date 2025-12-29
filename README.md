# EEG Dashboard with ML Predictions

A comprehensive Streamlit-based EEG analysis dashboard with integrated CNN-LSTM machine learning model for disease prediction.

## Features

- **EEG Signal Processing**: Raw signal analysis, frequency domain analysis, and band-pass filtering
- **ML Disease Prediction**: CNN-LSTM model for predicting diseases (Diabetes, Hypertension, Epilepsy, Anxiety, Depression, None)
- **Interactive Visualizations**: Plotly-based charts for time and frequency domain analysis
- **PDF Report Generation**: Professional medical reports with ML predictions
- **Patient Management**: Patient details tracking and case management

## Project Structure

```
eeg_dashboard_ml/
│
├── app.py                    # Main Streamlit application
├── config.py                 # Configuration settings
├── requirements.txt          # Python dependencies
│
├── data/
│   ├── raw/                  # PhysioNet EDF files or CSV files
│   └── processed/            # Converted numpy arrays
│
├── ml/
│   ├── model.py              # CNN-LSTM model architecture
│   ├── train.py              # Training script
│   ├── predict.py            # Prediction script
│   └── eeg_cnn_lstm_model.h5 # Trained model (generated after training)
│
└── processing/
    ├── signal_processing.py  # Signal preprocessing utilities
    └── features.py           # Feature extraction functions
```

## Installation

1. **Clone or navigate to the project directory:**
   ```bash
   cd eeg_dashboard_ml
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### 1. Training the ML Model

Before using the ML predictions, you need to train the model:

```bash
python ml/train.py
```

**Data Preparation:**
- Place your EEG CSV files in `data/raw/` directory
- CSV files should be semicolon-separated
- Include disease label in filename (e.g., `diabetes_patient1.csv`) or in a 'disease' column
- Supported diseases: Diabetes, Hypertension, Epilepsy, Anxiety, Depression, None

**Training Process:**
- The script will automatically:
  - Load and preprocess EEG data
  - Segment signals into sequences
  - Train the CNN-LSTM model
  - Save the trained model to `ml/eeg_cnn_lstm_model.h5`

### 2. Running the Dashboard

```bash
streamlit run app.py
```

The dashboard will open in your browser at `http://localhost:8501`

### 3. Using the Dashboard

1. **Enter Patient Details** (sidebar):
   - Fill in patient information
   - Select disease and condition
   - Click "Save Patient Details"

2. **Upload EEG Data**:
   - Upload a semicolon-separated CSV file with EEG channel data
   - Enable "ML Disease Prediction" checkbox
   - Click "Run Analysis"

3. **View Results**:
   - Summary table with frequency band analysis
   - ML prediction results with confidence scores
   - Interactive visualizations

4. **Download Reports**:
   - Processed CSV files (ZIP)
   - Medical report PDF (includes ML predictions)
   - EEG plots PDF

## Model Architecture

The CNN-LSTM model consists of:

1. **CNN Layers**: Extract spatial features from each EEG segment
   - 3 convolutional blocks with increasing filters (32, 64, 128)
   - Batch normalization and dropout for regularization
   - Global average pooling

2. **LSTM Layers**: Model temporal dependencies across segments
   - Two LSTM layers (128 and 64 units)
   - Dropout for regularization

3. **Dense Layers**: Classification head
   - Two fully connected layers (256, 128 units)
   - Softmax output for 6 disease classes

## Configuration

Edit `config.py` to customize:
- Sampling rate
- Segment length and overlap
- Model hyperparameters
- Number of channels
- Frequency bands

## Data Format

**Input CSV Format:**
- Semicolon-separated (`;`)
- Numeric EEG channel columns
- Optional: `event` column for event markers
- Columns `X1`, `X2`, `AD0`, `AD1` are automatically ignored

**Example:**
```csv
Channel1;Channel2;Channel3;event
0.123;0.456;0.789;0
0.234;0.567;0.890;0
...
```

## Troubleshooting

### Model Not Loading
- Ensure the model file exists: `ml/eeg_cnn_lstm_model.h5`
- Train the model first using `python ml/train.py`
- Check that TensorFlow is properly installed

### Import Errors
- Ensure all dependencies are installed: `pip install -r requirements.txt`
- Check Python version (3.8+ recommended)

### Data Processing Errors
- Verify CSV format (semicolon-separated)
- Ensure numeric data in columns
- Check that data has sufficient length (at least 1000 samples recommended)

## License

This project is for educational and research purposes.

## Notes

- ML predictions are for research purposes only and should not be used as a substitute for clinical diagnosis
- Always consult with medical professionals for actual diagnosis
- Model performance depends on training data quality and quantity

