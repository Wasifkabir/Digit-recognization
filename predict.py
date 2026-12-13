"""Load the trained model and evaluate/predict on the held-out test split."""
from pathlib import Path

import joblib
from sklearn.datasets import load_digits
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

model_path = Path(__file__).parent / "outputs" / "digits_svm.joblib"
if not model_path.exists():
    raise SystemExit("Run `python train.py` first to create the model.")

model = joblib.load(model_path)
digits = load_digits()
# Same split as train.py, so these images were never seen during training.
_, X_test, _, y_test = train_test_split(
    digits.data, digits.target, test_size=0.2, stratify=digits.target, random_state=42
)

pred = model.predict(X_test)
print(f"Held-out test accuracy: {accuracy_score(y_test, pred):.4f}\n")
for i in range(10):
    mark = "OK " if pred[i] == y_test[i] else "ERR"
    print(f"{mark} test image {i}: predicted={pred[i]} actual={y_test[i]}")
