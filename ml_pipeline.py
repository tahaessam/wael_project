import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler, MinMaxScaler
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    mean_squared_error,
    mean_absolute_error,
    r2_score,
)


def load_data(path: str = "customer_service_interactions.csv") -> pd.DataFrame:
    df = pd.read_csv(path)
    return df


def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Convert timestamp and extract date features
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df["year"] = df["timestamp"].dt.year
    df["month"] = df["timestamp"].dt.month
    df["day"] = df["timestamp"].dt.day
    df["day_of_week"] = df["timestamp"].dt.dayofweek

    # Convert boolean-like column
    if df["follow_up_required"].dtype == object:
        df["follow_up_required"] = df["follow_up_required"].map({"True": 1, "False": 0}).fillna(df["follow_up_required"])
    df["follow_up_required"] = df["follow_up_required"].astype(int)

    # Drop identifiers and text columns that are not features
    df = df.drop(columns=["interaction_id", "customer_id", "timestamp"], errors="ignore")

    # Fill missing values for numeric and categorical columns
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(include=[object]).columns.tolist()

    for col in numeric_cols:
        df[col] = df[col].fillna(df[col].median())
    for col in categorical_cols:
        df[col] = df[col].fillna(df[col].mode().iloc[0] if not df[col].mode().empty else "Unknown")

    return df


def encode_features(df: pd.DataFrame, target_column: str = "resolution_status"):
    df = df.copy()
    label_encoder = LabelEncoder()
    targets = df[target_column].copy()
    y = label_encoder.fit_transform(targets)

    features = df.drop(columns=[target_column])
    categorical_cols = features.select_dtypes(include=[object]).columns.tolist()
    features_encoded = pd.get_dummies(features, columns=categorical_cols, drop_first=True)

    return features_encoded, y, label_encoder


def select_features_chi2(X: pd.DataFrame, y: np.ndarray, k: int = 10):
    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X.values)
    selector = SelectKBest(score_func=chi2, k=min(k, X.shape[1]))
    selector.fit(X_scaled, y)
    selected = X.columns[selector.get_support(indices=True)].tolist()
    scores = dict(zip(X.columns, selector.scores_))
    return selected, scores


def select_features_correlation(df: pd.DataFrame, target_column: str = "resolution_status", k: int = 10):
    df = df.copy()
    if target_column not in df.columns:
        raise ValueError(f"Target column {target_column} not found")
    df[target_column] = LabelEncoder().fit_transform(df[target_column])

    # Encode categorical features
    categorical_cols = df.select_dtypes(include=[object]).columns.tolist()
    if categorical_cols:
        df_encoded = pd.get_dummies(df, columns=categorical_cols, drop_first=True)
    else:
        df_encoded = df

    corr = df_encoded.corr()[target_column].abs().sort_values(ascending=False)
    selected = corr.index.drop(target_column).tolist()[:k]
    return selected, corr.to_dict()


def train_classification_models(X_train, X_test, y_train, y_test):
    results = {}

    classifiers = {
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Naive Bayes": GaussianNB(),
        "Neural Network": MLPClassifier(random_state=42, max_iter=500),
    }

    for name, model in classifiers.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        results[name] = {
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred, average="weighted", zero_division=0),
            "recall": recall_score(y_test, y_pred, average="weighted", zero_division=0),
            "f1": f1_score(y_test, y_pred, average="weighted", zero_division=0),
            "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
            "classification_report": classification_report(y_test, y_pred, zero_division=0),
        }

    return results


def train_regression_model(X_train, X_test, y_train, y_test):
    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    return {
        "mse": mean_squared_error(y_test, y_pred),
        "mae": mean_absolute_error(y_test, y_pred),
        "r2": r2_score(y_test, y_pred),
        "predictions": y_pred.tolist(),
    }


def train_clustering(X, n_clusters: int = 3):
    model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = model.fit_predict(X)
    return {
        "cluster_centers": model.cluster_centers_.tolist(),
        "labels": labels.tolist(),
        "inertia": float(model.inertia_),
    }


def prepare_regression_data(df: pd.DataFrame, target_column: str = "customer_satisfaction"):
    df = df.copy()
    if target_column not in df.columns:
        raise ValueError(f"Regression target {target_column} not found")
    y = df[target_column].astype(float).values
    X = df.drop(columns=[target_column])
    categorical_cols = X.select_dtypes(include=[object]).columns.tolist()
    X_encoded = pd.get_dummies(X, columns=categorical_cols, drop_first=True)
    return X_encoded, y


def run_all():
    df = load_data()
    df = preprocess_data(df)

    # Classification task
    classification_target = "resolution_status"
    X_class, y_class, label_encoder = encode_features(df, classification_target)
    X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(
        X_class, y_class, test_size=0.2, random_state=42, stratify=y_class
    )

    classification_results = train_classification_models(X_train_c, X_test_c, y_train_c, y_test_c)

    chi2_selected, chi2_scores = select_features_chi2(X_class, y_class, k=10)
    correlation_selected, correlation_scores = select_features_correlation(df, classification_target, k=10)

    # Regression task
    regression_target = "customer_satisfaction"
    X_reg, y_reg = prepare_regression_data(df.drop(columns=[classification_target]), regression_target)
    X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(
        X_reg, y_reg, test_size=0.2, random_state=42
    )
    regression_results = train_regression_model(X_train_r, X_test_r, y_train_r, y_test_r)

    # Clustering task
    scaler = StandardScaler()
    X_cluster = scaler.fit_transform(X_class.values)
    clustering_results = train_clustering(X_cluster, n_clusters=3)

    summary = {
        "classification_results": classification_results,
        "feature_selection": {
            "chi2_selected": chi2_selected,
            "correlation_selected": correlation_selected,
        },
        "regression_results": regression_results,
        "clustering_results": clustering_results,
        "label_mapping": dict(enumerate(label_encoder.classes_)),
    }

    return summary


def display_summary(summary: dict):
    print("\n=== Classification Results ===")
    for model_name, metrics in summary["classification_results"].items():
        print(f"\nModel: {model_name}")
        print(f"Accuracy: {metrics['accuracy']:.4f}")
        print(f"Precision: {metrics['precision']:.4f}")
        print(f"Recall: {metrics['recall']:.4f}")
        print(f"F1 Score: {metrics['f1']:.4f}")
        print("Confusion Matrix:")
        for row in metrics["confusion_matrix"]:
            print(row)

    print("\n=== Feature Selection ===")
    print("Chi2 selected features:", summary["feature_selection"]["chi2_selected"])
    print("Correlation selected features:", summary["feature_selection"]["correlation_selected"])

    print("\n=== Regression Results ===")
    print(f"MSE: {summary['regression_results']['mse']:.4f}")
    print(f"MAE: {summary['regression_results']['mae']:.4f}")
    print(f"R2: {summary['regression_results']['r2']:.4f}")

    print("\n=== Clustering Results ===")
    print(f"Inertia: {summary['clustering_results']['inertia']:.4f}")
    print(f"Cluster centers count: {len(summary['clustering_results']['cluster_centers'])}")


if __name__ == "__main__":
    summary = run_all()
    display_summary(summary)
