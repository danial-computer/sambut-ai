"""
Evaluation script for the SAMBUT sign language recognition model.
"""
import argparse
import os
import logging
import time
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import seaborn as sns

from config import (
    LOGS_DIR,
    INTENT_CLASSES
)
from pipeline.preprocessor import Preprocessor
from models.lstm_classifier import load_trained_model

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def plot_confusion_matrix(y_true, y_pred, classes, save_path):
    """
    Plots and saves the confusion matrix.
    """
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes)
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    logger.info(f"Confusion matrix saved to {save_path}")

def measure_latency(model, sample_input, num_runs=100):
    """
    Measures the average inference latency.
    """
    latencies = []
    # Warmup
    for _ in range(10):
        model.predict(sample_input, verbose=0)
        
    for _ in range(num_runs):
        start_time = time.time()
        model.predict(sample_input, verbose=0)
        end_time = time.time()
        latencies.append((end_time - start_time) * 1000)  # ms
        
    avg_latency = np.mean(latencies)
    return avg_latency

def main():
    parser = argparse.ArgumentParser(description="Evaluate the SAMBUT model.")
    parser.add_argument('--model_path', type=str, required=True, help="Path to the trained model checkpoint.")
    parser.add_argument('--data_dir', type=str, required=True, help="Path to processed data directory.")
    args = parser.parse_args()

    os.makedirs(LOGS_DIR, exist_ok=True)
    report_path = os.path.join(LOGS_DIR, 'evaluation_report.txt')

    logger.info(f"Loading model from {args.model_path}...")
    model = load_trained_model(args.model_path)

    logger.info(f"Loading test data from {args.data_dir}...")
    preprocessor = Preprocessor()
    # Load the same scaler used during training for consistent evaluation
    scaler_path = os.path.join(os.path.dirname(args.model_path), 'scaler.joblib')
    if os.path.exists(scaler_path):
        preprocessor.load_scaler(scaler_path)
        logger.info(f"Loaded scaler from {scaler_path}")
    data = preprocessor.prepare_training_data(args.data_dir)
    X_test, y_test = data['X_test'], data['y_test']
    
    logger.info("Generating predictions...")
    y_pred_probs = model.predict(X_test, verbose=1)
    y_pred = np.argmax(y_pred_probs, axis=1)

    # Metrics
    acc = accuracy_score(y_test, y_pred)
    target_names = INTENT_CLASSES[:len(np.unique(y_test))]
    
    class_report = classification_report(y_test, y_pred, target_names=target_names)
    logger.info(f"Overall Accuracy: {acc:.4f}")
    logger.info("Classification Report:\n" + class_report)
    
    # Latency
    sample_input = X_test[:1]
    avg_latency = measure_latency(model, sample_input, num_runs=100)
    logger.info(f"Average Inference Latency: {avg_latency:.2f} ms")

    # Confusion matrix
    cm_path = os.path.join(LOGS_DIR, 'confusion_matrix.png')
    plot_confusion_matrix(y_test, y_pred, target_names, cm_path)

    # Save report
    with open(report_path, 'w') as f:
        f.write("SAMBUT Model Evaluation Report\n")
        f.write("="*30 + "\n\n")
        f.write(f"Model Path: {args.model_path}\n")
        f.write(f"Data Dir: {args.data_dir}\n")
        f.write(f"Overall Accuracy: {acc:.4f}\n\n")
        f.write("Classification Report:\n")
        f.write(class_report + "\n\n")
        f.write(f"Average Inference Latency (over 100 runs): {avg_latency:.2f} ms\n")
        f.write(f"Confusion Matrix saved to: {cm_path}\n")
        
    logger.info(f"Evaluation report saved to {report_path}")

if __name__ == "__main__":
    main()
