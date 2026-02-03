import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib
import os

# Load dataset
df = pd.read_csv("all_gestures.csv", header=None)

# 🔥 Remove classes with <2 samples
label_counts = df.iloc[:, -1].value_counts()
valid_labels = label_counts[label_counts >= 2].index
df = df[df.iloc[:, -1].isin(valid_labels)]

# Features & labels
X = df.iloc[:, :-1]
y = df.iloc[:, -1]

print("Samples per class:")
print(y.value_counts())

# Train-test split (SAFE now)
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Model
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=20,
    random_state=42,
    n_jobs=-1   # 🔥 faster
)

# Train
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)
print(f"✅ Accuracy: {accuracy * 100:.2f}%")

# Save model
os.makedirs("model", exist_ok=True)
joblib.dump(model, "model/sign_modelss.pkl")

print("✅ Model trained and saved as model/sign_model.pkl")
