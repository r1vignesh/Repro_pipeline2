import pandas as pd
import numpy as np
import os
import yaml
import logging
from typing import Tuple
from sklearn.feature_extraction.text import TfidfVectorizer

# Configure logging
os.makedirs("logs", exist_ok=True)
logging.basicConfig(
    filename="logs/feature_engg.log",
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)

def load_params(params_path: str = "params.yaml") -> dict:
    with open(params_path, "r") as file:
        params = yaml.safe_load(file)
    logging.info(f"Parameters loaded from {params_path}")
    return params

def load_data(train_path: str, test_path: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    train_data = pd.read_csv(train_path).dropna(subset=["content"])
    test_data = pd.read_csv(test_path).dropna(subset=["content"])
    logging.info(f"Loaded train data from {train_path} with shape {train_data.shape}")
    logging.info(f"Loaded test data from {test_path} with shape {test_data.shape}")
    return train_data, test_data

def extract_features(
    X_train: np.ndarray,
    X_test: np.ndarray,
    max_features: int = None
) -> Tuple[np.ndarray, np.ndarray, TfidfVectorizer]:
    vectorizer = TfidfVectorizer(max_features=max_features)
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)
    logging.info("TF-IDF feature extraction completed.")
    return X_train_tfidf, X_test_tfidf, vectorizer

def save_features(
    X_train_tfidf, y_train, X_test_tfidf, y_test, output_dir: str = "data/interim"
) -> None:
    os.makedirs(output_dir, exist_ok=True)
    train_df = pd.DataFrame(X_train_tfidf.toarray())
    train_df["sentiment"] = y_train
    test_df = pd.DataFrame(X_test_tfidf.toarray())
    test_df["sentiment"] = y_test

    train_path = os.path.join(output_dir, "train_tfidf.csv")
    test_path = os.path.join(output_dir, "test_tfidf.csv")

    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)

    logging.info(f"Saved train features to {train_path}")
    logging.info(f"Saved test features to {test_path}")

def main() -> None:
    try:
        params = load_params()
        max_features = params["feature_engg"].get("max_features", None)

        train_data, test_data = load_data(
            "data/processed/train.csv",
            "data/processed/test.csv"
        )

        X_train = train_data["content"].values
        y_train = train_data["sentiment"].values
        X_test = test_data["content"].values
        y_test = test_data["sentiment"].values

        X_train_tfidf, X_test_tfidf, _ = extract_features(X_train, X_test, max_features)
        save_features(X_train_tfidf, y_train, X_test_tfidf, y_test)

        logging.info("Feature engineering pipeline completed successfully.")
    except Exception as e:
        logging.critical(f"Pipeline failed: {e}")
        raise

if __name__ == "__main__":
    main()