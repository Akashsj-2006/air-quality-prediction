import joblib
import sys

MODEL_PATH = "data/pm_model.pkl"

def load_model():
    return joblib.load(MODEL_PATH)

def predict_pm25(aod, temp, humidity, wind_speed):
    model = load_model()
    prediction = model.predict([[aod, temp, humidity, wind_speed]])
    return prediction[0]

if __name__ == "__main__":
    if len(sys.argv) != 5:
        print("Usage: python src/predict.py <AOD> <Temperature> <Humidity> <WindSpeed>")
        sys.exit(1)

    aod = float(sys.argv[1])
    temp = float(sys.argv[2])
    humidity = float(sys.argv[3])
    wind_speed = float(sys.argv[4])

    result = predict_pm25(aod, temp, humidity, wind_speed)
    print(f"Predicted PM2.5: {result:.2f} µg/m³")
