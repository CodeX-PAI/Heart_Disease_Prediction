# evaluate.py — Member 3: Evaluation & Serialization

import joblib
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
)

from data_prep import load_train_data
from train_pipeline import tune_model

# 1. Get the same 80/20 split Member 1 made (random_state=42 is fixed, so it's identical)
X_train, X_test, y_train, y_test = load_train_data()

# 2. Train/tune on the training split ONLY (Member 2's function)
grid_search = tune_model(X_train, y_train)
print("Best Parameters:", grid_search.best_params_)
print("Best 5-Fold CV F1:", round(grid_search.best_score_, 4))

# 3. Best estimator from the grid search
best_model = grid_search.best_estimator_

# 4. Predict on the untouched test set
y_pred = best_model.predict(X_test)

# 5. Metrics
acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred)
rec = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("=" * 40)
print("FINAL TEST SET EVALUATION")
print("=" * 40)
print(f"Accuracy : {acc:.4f}")
print(f"Precision: {prec:.4f}")
print(f"Recall   : {rec:.4f}")
print(f"F1-Score : {f1:.4f}")
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# 6. Save the model
joblib.dump(best_model, "heart_model.joblib")
print("\nModel saved as heart_model.joblib")

# 7. Verify reload
loaded_model = joblib.load("heart_model.joblib")
print("\nReload check — first 5 predictions:", loaded_model.predict(X_test.iloc[:5]))
print("Actual first 5 labels            :", y_test.iloc[:5].values)
