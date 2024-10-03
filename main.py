import logging

import pandas as pd

from random_forest import train


def main():
    df = pd.read_csv("sensors.csv")
    rf_model = train(df)

    # Example inference
    new_data = pd.DataFrame(
        {
            "GPS Latitude": [0],
            "GPS Longitude": [0],
            "GPS Altitude": [3.92],
            "Heading": [350],
            "Roll": [-5.269883681],
            "Pitch": [2.46700307],
            "Yaw": [-9.156906771],
            "Accelerometer X": [0],
            "Accelerometer Y": [0],
            "Accelerometer Z": [0],
        }
    )

    # Log predictions
    rf_inference = rf_model.predict(new_data)
    logging.info("\nRandom Forest Predictions:")
    for i, pred in enumerate(rf_inference[0], 1):
        logging.info(f"RC Channel {i}: {pred:.2f}")


if __name__ == "__main__":
    main()
