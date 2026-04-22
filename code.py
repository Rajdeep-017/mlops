import mlflow
import mlflow.sklearn
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# 1. Load and Preprocess
iris = load_iris()
X_train, X_test, y_train, y_test = train_test_split(iris.data, iris.target, test_size=0.2)

# 2. Start MLflow Experiment
mlflow.set_experiment("Iris_Classification")

def train_model(n_estimators, max_depth):
    with mlflow.start_run():
        # Define Model
        model = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth)
        model.fit(X_train, y_train)
        
        # Predict & Evaluate
        predictions = model.predict(X_test)
        acc = accuracy_score(y_test, predictions)
        
        # 3. Log Hyperparameters and Metrics
        mlflow.log_param("n_estimators", n_estimators)
        mlflow.log_param("max_depth", max_depth)
        mlflow.log_metric("accuracy", acc)
        
        # 4. Log the Model (Versioning)
        mlflow.sklearn.log_model(model, "model")
        
        print(f"Run Finished: Estimators={n_estimators}, Depth={max_depth}, Accuracy={acc}")

# Run multiple variations
train_model(n_estimators=10, max_depth=2)
train_model(n_estimators=50, max_depth=5)
train_model(n_estimators=100, max_depth=10)