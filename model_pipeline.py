import os
import pandas as pd
import joblib
import mlflow
import mlflow.sklearn
from es_logger import send_run_to_es
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

# Dictionnaire des modèles disponibles
MODELS = {
    "random_forest": lambda: RandomForestClassifier(n_estimators=100, random_state=42),
    "logistic_regression": lambda: LogisticRegression(max_iter=1000),
    "decision_tree": lambda: DecisionTreeClassifier(random_state=42),
    "gradient_boosting": lambda: GradientBoostingClassifier(random_state=42),
    "knn": lambda: KNeighborsClassifier(n_neighbors=5),
    "svm": lambda: SVC(kernel="rbf"),
}


# Configuration MLflow (Étape 03 : backend SQLite)
# Commentez la ligne suivante si vous utilisez le stockage local par défaut (./mlruns)
mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
mlflow.set_experiment("churn_prediction")

# Variable globale pour regrouper train, evaluate et save dans le même run MLflow
_current_run_id = None


# préparation de données
def prepare_data(filename):

    df = pd.read_csv(filename)

    encoder = LabelEncoder()
    df['Gender'] = encoder.fit_transform(df['Gender'])

    df = df.drop(['Surname', 'Geography'], axis=1)

    x = df.drop(['Exited', 'RowNumber', 'CustomerId'], axis=1)
    y = df['Exited']

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=1
    )

    return x_train, x_test, y_train, y_test


# entrainement modele
def train_model(x_train, y_train, model_name="random_forest"):

    global _current_run_id

    if model_name not in MODELS:
        raise ValueError(f"Modèle inconnu: {model_name}. Choix: {list(MODELS)}")


    model = MODELS[model_name]()
    model.fit(x_train, y_train)

    with mlflow.start_run(run_name=model_name) as run:
        _current_run_id = run.info.run_id
        mlflow.set_tag("model_type", model_name)
        mlflow.log_param("model_name", model_name)
        mlflow.log_params(model.get_params())
        mlflow.sklearn.log_model(
            model,
            name=f"{model_name}_model",
            serialization_format="cloudpickle"
        )
    return model


# evaluation modele
def evaluate_model(model, x_test, y_test):

    y_pred = model.predict(x_test)

    accuracy = accuracy_score(y_test, y_pred)
    matrix = confusion_matrix(y_test, y_pred)

    print("Accuracy score:", accuracy * 100)
    print("Confusion Matrix:")
    print(matrix)

    with mlflow.start_run(run_id=_current_run_id):
        mlflow.log_metric("accuracy", accuracy)

        with open("confusion_matrix.txt", "w") as f:
            f.write(str(matrix))
        mlflow.log_artifact("confusion_matrix.txt", artifact_path="evaluation")
    send_run_to_es(_current_run_id, "evaluation")
    return accuracy, matrix


# enregistrement modele
def save_model(model, filename="classifier.joblib"):

    joblib.dump(model, filename)
    with mlflow.start_run(run_id=_current_run_id):
        mlflow.log_artifact(filename, artifact_path="joblib_model")
    send_run_to_es(_current_run_id, "save")


# Load model
def load_model(filename="classifier.joblib"):

    model = joblib.load(filename)
    return model
