import os
import mlflow
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
mlflow.set_experiment("Heart_Disease_CI")

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "namadataset_preprocessing")


def load_data():
    train = pd.read_csv(os.path.join(DATA_DIR, "train_preprocessed.csv"))
    test = pd.read_csv(os.path.join(DATA_DIR, "test_preprocessed.csv"))
    X_train, y_train = train.drop(columns=["target"]), train["target"]
    X_test, y_test = test.drop(columns=["target"]), test["target"]
    return X_train, X_test, y_train, y_test


def main():
    X_train, X_test, y_train, y_test = load_data()

    with mlflow.start_run(run_name="rf_ci"):
        mlflow.sklearn.autolog(registered_model_name="HeartDiseaseModel")
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        mlflow.log_metric("test_accuracy", accuracy_score(y_test, y_pred))
        mlflow.log_metric("test_precision", precision_score(y_test, y_pred))
        mlflow.log_metric("test_recall", recall_score(y_test, y_pred))
        mlflow.log_metric("test_f1", f1_score(y_test, y_pred))

    print("CI modelling selesai.")


if __name__ == "__main__":
    main()
