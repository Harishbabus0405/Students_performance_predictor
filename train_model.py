import pickle

import pandas as pd
from sklearn.ensemble import RandomForestClassifier

# Load dataset
df = pd.read_csv("student_performance.csv")

# Select input columns
X = df[["weekly_study_hours", "attendance", "class_participation"]]

# Target column
y = df["grade"]

# Train model
model = RandomForestClassifier(
	n_estimators=80,
	max_depth=12,
	min_samples_leaf=2,
	n_jobs=1,
	random_state=42,
)
model.fit(X, y)

# Save trained model
with open("model.pkl", "wb") as file:
	pickle.dump(model, file)

print("Model trained and saved!")
