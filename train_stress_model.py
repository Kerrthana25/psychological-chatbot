"""
CLI for training the stress classification model from a CSV.
Usage:
    python train_stress_model.py --csv data/stress_dataset.csv
"""
import argparse
from stress_model import train_from_csv

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True, help="Path to CSV with columns 'text' and 'stress_level'")
    args = parser.parse_args()

    result = train_from_csv(args.csv)
    print("Training finished.")
    print("Accuracy:", result["accuracy"])
    print("Classification report:\n", result["report"])
    print("Model path:", result["model_path"])