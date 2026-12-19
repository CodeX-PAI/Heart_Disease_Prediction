from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline 
from sklearn.preprocessing import StandardScaler

from data_prep import load_train_data


def build_pipeline(random_state=42):
    return Pipeline([
        ("scaler", StandardScaler()),
        ("rf", RandomForestClassifier(random_state=random_state))
    ])


def tune_model(X_train, y_train):
    pipe = build_pipeline(random_state=42)

    param_grid = {
        "rf__n_estimators": [50, 100, 200],
        "rf__max_depth": [None, 10, 20]
    }

    grid_search = GridSearchCV(
        estimator=pipe,
        param_grid=param_grid,
        cv=5,
        scoring="f1",
        n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    return grid_search


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = load_train_data()
    print(f"Train rows: {len(X_train)} | Test rows: {len(X_test)}")

    grid = tune_model(X_train, y_train)
    print("Best Parameters:", grid.best_params_)
    print("Best 5-Fold CV Score (F1):", round(grid.best_score_, 4))