import joblib
import numpy as np

# Load scaler once
scaler = joblib.load("models/standard_scaler.joblib")

def preprocess_input(data_dict):
    """
    Converts input dictionary to numpy array and scales it using the saved scaler.
    """
    data = np.array([list(data_dict.values())]).reshape(1, -1)
    scaled = scaler.transform(data)
    return scaled
