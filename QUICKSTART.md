# Quick Start Guide

## Step 1: Install Dependencies

```bash
pip install -r requirements.txt
```

## Step 2: Prepare Training Data (Optional - for ML predictions)

1. Create CSV files with your EEG data
2. Place them in `data/raw/` directory
3. Include disease label in filename (e.g., `diabetes_patient1.csv`, `epilepsy_patient2.csv`)
4. Supported diseases: `Diabetes`, `Hypertension`, `Epilepsy`, `Anxiety`, `Depression`, `None`

**CSV Format:**
- Semicolon-separated (`;`)
- First row: column names (channel names)
- Numeric data only
- Example:
  ```
  Channel1;Channel2;Channel3;Channel4
  0.123;0.456;0.789;0.234
  0.234;0.567;0.890;0.345
  ...
  ```

## Step 3: Train the Model (Optional)

If you want ML predictions, train the model:

```bash
python ml/train.py
```

This will:
- Load data from `data/raw/`
- Train the CNN-LSTM model
- Save model to `ml/eeg_cnn_lstm_model.h5`

**Note:** If you skip training, the dashboard will still work but ML predictions won't be available.

## Step 4: Run the Dashboard

```bash
streamlit run app.py
```

The dashboard will open at `http://localhost:8501`

## Step 5: Use the Dashboard

1. **Enter Patient Details** (left sidebar)
   - Fill in patient information
   - Click "Save Patient Details"

2. **Upload EEG CSV File**
   - Click "Browse files" and select your CSV
   - Enable "ML Disease Prediction" (if model is trained)
   - Click "Run Analysis"

3. **View Results**
   - See summary table
   - View ML predictions (if enabled)
   - Explore interactive charts

4. **Download Reports**
   - Switch to "Disable" mode in Post-processing
   - Download CSV files, PDF reports

## Troubleshooting

### "ML Model Not Available"
- Train the model first: `python ml/train.py`
- Ensure `ml/eeg_cnn_lstm_model.h5` exists

### Import Errors
- Install dependencies: `pip install -r requirements.txt`
- Check Python version (3.8+)

### CSV Format Errors
- Use semicolon separator (`;`)
- Ensure numeric data only
- Remove any text columns except channel names

## Example Workflow

1. **Without ML (Basic Analysis):**
   - Just upload CSV and run analysis
   - Get frequency band analysis
   - Generate PDF reports

2. **With ML (Full Features):**
   - Train model with your data
   - Upload new patient data
   - Get disease predictions
   - Generate reports with ML predictions

## Next Steps

- Customize `config.py` for your data
- Add more training data for better accuracy
- Adjust model hyperparameters in `config.py`

