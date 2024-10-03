import pandas as pd
import numpy as np
import logging
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.metrics import (
    mean_squared_error,
    r2_score,
    mean_absolute_error,
    explained_variance_score,
)
from sklearn.inspection import permutation_importance

# Setting up logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)

# Load and prepare data (using your provided sample)
# data = {
#     'Timestamp': ['2024-09-29_17-52-13-782', '2024-09-29_17-52-13-922', '2024-09-29_17-52-13-973', '2024-09-29_17-52-14-023'],
#     'RC Channel 1': [1498, 1498, 1498, 1498],
#     'RC Channel 2': [1503, 1503, 1503, 1503],
#     'RC Channel 3': [1006, 1006, 1006, 1006],
#     'RC Channel 4': [1497, 1497, 1497, 1497],
#     'RC Channel 5': [1500, 1500, 1500, 1500],
#     'RC Channel 6': [1942, 1942, 1942, 1942],
#     'RC Channel 7': [1500, 1500, 1500, 1500],
#     'RC Channel 8': [1499, 1499, 1499, 1499],
#     'GPS Latitude': [0, 0, 0, 0],
#     'GPS Longitude': [0, 0, 0, 0],
#     'GPS Altitude': [3.92, 3.92, 3.92, 3.92],
#     'Heading': [350, 350, 350, 350],
#     'Roll': [-5.269883681, -5.269883681, -5.269883681, -5.269883681],
#     'Pitch': [2.46700307, 2.46700307, 2.46700307, 2.46700307],
#     'Yaw': [-9.156906771, -9.156906771, -9.156906771, -9.156906771],
#     'Accelerometer X': [0, 0, 0, 0],
#     'Accelerometer Y': [0, 0, 0, 0],
#     'Accelerometer Z': [0, 0, 0, 0],
# }

# df = pd.DataFrame(data)

df = pd.read_csv("sensors.csv")


def train(df):
    # Prepare features and targets
    features = df.drop(["Timestamp"] + [f"RC Channel {i}" for i in range(1, 9)], axis=1)
    targets = df[[f"RC Channel {i}" for i in range(1, 9)]]

    # Split the dataset
    X_train, X_test, y_train, y_test = train_test_split(
        features, targets, test_size=0.2, random_state=42
    )

    logging.info(f"Training set shape: {X_train.shape}")
    logging.info(f"Test set shape: {X_test.shape}")

    # Random Forest
    rf_model = MultiOutputRegressor(
        RandomForestRegressor(n_estimators=100, random_state=42)
    )

    # Train the model and log progress
    logging.info("Training the Random Forest model...")
    rf_model.fit(X_train, y_train)
    logging.info("Training completed.")

    # Cross-validation
    cv_scores = cross_val_score(
        rf_model, features, targets, cv=5, scoring="neg_mean_squared_error"
    )
    logging.info(f"Cross-validation MSE scores: {-cv_scores}")
    logging.info(
        f"Mean CV MSE: {-cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})"
    )

    # Predictions
    rf_predictions = rf_model.predict(X_test)

    # Evaluate models and log results
    def evaluate_predictions(y_true, y_pred):
        return {
            "Mean Squared Error": mean_squared_error(y_true, y_pred),
            "Root Mean Squared Error": np.sqrt(mean_squared_error(y_true, y_pred)),
            "R-squared": r2_score(y_true, y_pred),
            "Mean Absolute Error": mean_absolute_error(y_true, y_pred),
            "Explained Variance Score": explained_variance_score(y_true, y_pred),
        }

    rf_metrics = evaluate_predictions(y_test, rf_predictions)

    logging.info("Random Forest Metrics:")
    for metric, value in rf_metrics.items():
        logging.info(f"{metric}: {value:.4f}")

    # Feature importance
    feature_importance = permutation_importance(
        rf_model, X_test, y_test, n_repeats=10, random_state=42
    )
    feature_importance_df = pd.DataFrame(
        {"feature": X_test.columns, "importance": feature_importance.importances_mean}
    )
    feature_importance_df = feature_importance_df.sort_values(
        "importance", ascending=False
    )

    logging.info("\nFeature Importance:")
    logging.info(feature_importance_df.to_string(index=False))

    return rf_model
