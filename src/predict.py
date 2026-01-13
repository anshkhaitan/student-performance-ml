import joblib
import numpy as np
import pandas as pd
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "model", "model.pkl")

model = joblib.load(MODEL_PATH)
feature_names = ["studytime", "failures", "absences", "G1", "G2"]

sample_student = pd.DataFrame(
    [[2, 0, 5, 14, 15]],
    columns=feature_names
)

prediction = model.predict(sample_student)


print(f"Predicted Final Grade (G3): {prediction[0]:.2f}")
