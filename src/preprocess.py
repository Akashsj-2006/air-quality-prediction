import pandas as pd
import numpy as np
import os

# Input & Output paths
RAW_DATA_PATH = "data/raw_pm_data.csv"   # You will put your raw CSV here
PROCESSED_DATA_PATH = "data/processed_pm_data.csv"

def load_data():
    """Load raw PM data."""
    if not os.path.exists(RAW_DATA_PATH):
        raise FileNotFoundError(f"Raw data not found at {RAW_DATA_PATH}")
    df = pd.read_csv(RAW_DATA_PATH)
    print(f"Loaded {df.shape[0]} rows, {df.shape[1]} columns")
    return df

def clean_data(df):
    """Clean and prepare dataset."""
    # Remove rows with missing target (PM2.5 or PM10)
    df = df.dropna(subset=["PM2.5", "PM10"])
    
    # Fill other missing values with median
    df = df.fillna(df.median(numeric_only=True))
    
    # Add placeholder satellite & weather features (for testing)
    df["AOD"] = np.random.uniform(0.1, 1.5, size=len(df))
    df["Temperature"] = np.random.uniform(15, 40, size=len(df))
    df["Humidity"] = np.random.uniform(20, 90, size=len(df))
    df["WindSpeed"] = np.random.uniform(0.5, 5, size=len(df))
    
    return df

def save_data(df):
    """Save processed data."""
    df.to_csv(PROCESSED_DATA_PATH, index=False)
    print(f"Processed data saved to {PROCESSED_DATA_PATH}")

if __name__ == "__main__":
    df = load_data()
    df = clean_data(df)
    save_data(df)
