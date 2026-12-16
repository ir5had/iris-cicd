import os
import joblib

def test_model_file_exists():
    assert os.path.exists("model.joblib"), "model.joblib was not found"

def test_model_prediction():
    model = joblib.load("model.joblib")
    sample = [[5.1, 3.5, 1.4, 0.2]]
    prediction = model.predict(sample)
    assert prediction[0] in [0, 1, 2], "Prediction is not a valid Iris Class"