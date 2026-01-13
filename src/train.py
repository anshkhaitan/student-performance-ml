import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error
import joblib
import os
df = pd.read_csv("data/student-mat.csv", sep=";")

features = ["studytime", "failures", "absences", "G1", "G2"]
X = df[features]
y = df["G3"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)

print(f"R² Score: {r2:.2f}")
print(f"MAE: {mae:.2f}")

os.makedirs("model", exist_ok=True)
joblib.dump(model, "model/model.pkl")
