import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import joblib
import os

PROCESSED_DATA_PATH = "data/processed_pm_data.csv"
MODEL_PATH = "data/pm_model.pkl"

def load_data():
    if not os.path.exists(PROCESSED_DATA_PATH):
        raise FileNotFoundError(f"{PROCESSED_DATA_PATH} not found. Run preprocessing first.")
    df = pd.read_csv(PROCESSED_DATA_PATH)
    return df

def train_model(df):
    # Features and target
    X = df[["AOD", "Temperature", "Humidity", "WindSpeed"]]
    y = df["PM2.5"]

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Train Random Forest
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    # Evaluate
    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print(f"Model trained! MSE: {mse:.2f}, R²: {r2:.2f}")

    return model

def save_model(model):
    joblib.dump(model, MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")

if __name__ == "__main__":
    df = load_data()
    model = train_model(df)
    save_model(model)
