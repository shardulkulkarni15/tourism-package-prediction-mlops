
import pandas as pd
import joblib
import mlflow
import mlflow.sklearn

import xgboost as xgb

from sklearn.compose import make_column_transformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


# Load train and test data
Xtrain = pd.read_csv("Xtrain.csv")
Xtest = pd.read_csv("Xtest.csv")
ytrain = pd.read_csv("ytrain.csv").squeeze()
ytest = pd.read_csv("ytest.csv").squeeze()


# Identify numerical and categorical columns
categorical_cols = Xtrain.select_dtypes(include=["object"]).columns
numerical_cols = Xtrain.select_dtypes(exclude=["object"]).columns


# Preprocessing
preprocessor = make_column_transformer(
    (StandardScaler(), numerical_cols),
    (OneHotEncoder(handle_unknown="ignore"), categorical_cols)
)


# XGBoost model
model = xgb.XGBClassifier(
    random_state=42,
    eval_metric="logloss"
)


# Complete pipeline
pipeline = make_pipeline(
    preprocessor,
    model
)


# Hyperparameter grid
param_grid = {
    "xgbclassifier__n_estimators": [100, 200],
    "xgbclassifier__max_depth": [3, 5],
    "xgbclassifier__learning_rate": [0.05, 0.1]
}


# GridSearchCV
grid_search = GridSearchCV(
    pipeline,
    param_grid,
    scoring="f1",
    cv=3,
    n_jobs=-1
)


# MLflow experiment
mlflow.set_experiment("Tourism Package Prediction")

with mlflow.start_run():

    grid_search.fit(Xtrain, ytrain)

    best_model = grid_search.best_estimator_

    predictions = best_model.predict(Xtest)

    accuracy = accuracy_score(ytest, predictions)
    precision = precision_score(ytest, predictions)
    recall = recall_score(ytest, predictions)
    f1 = f1_score(ytest, predictions)

    # Log parameters
    mlflow.log_params(grid_search.best_params_)

    # Log metrics
    mlflow.log_metric("accuracy", accuracy)
    mlflow.log_metric("precision", precision)
    mlflow.log_metric("recall", recall)
    mlflow.log_metric("f1_score", f1)

    print("Best Parameters:", grid_search.best_params_)
    print("Accuracy:", accuracy)
    print("Precision:", precision)
    print("Recall:", recall)
    print("F1 Score:", f1)


# Save best model
joblib.dump(
    best_model,
    "tourism_project/deployment/tourism_model.pkl"
)

print("Model saved successfully.")
