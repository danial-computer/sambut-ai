"""
Training script for the SAMBUT sign language recognition model.
"""
import argparse
import os
import logging
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau, TensorBoard
from tensorflow.keras.optimizers import Adam
import matplotlib.pyplot as plt

from config import (
    NUM_CLASSES,
    TOTAL_FEATURE_DIM,
    SEQUENCE_LENGTH,
    BATCH_SIZE,
    LEARNING_RATE,
    NUM_EPOCHS,
    EARLY_STOPPING_PATIENCE,
    LOGS_DIR,
    CHECKPOINTS_DIR
)
from pipeline.preprocessor import Preprocessor
from models.lstm_classifier import build_model

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def plot_history(history, save_path):
    """
    Plots training and validation accuracy and loss.
    """
    acc = history.history.get('accuracy', [])
    val_acc = history.history.get('val_accuracy', [])
    loss = history.history.get('loss', [])
    val_loss = history.history.get('val_loss', [])
    epochs = range(1, len(acc) + 1)

    plt.figure(figsize=(12, 5))

    # Accuracy plot
    plt.subplot(1, 2, 1)
    plt.plot(epochs, acc, 'b', label='Training accuracy')
    if val_acc:
        plt.plot(epochs, val_acc, 'r', label='Validation accuracy')
    plt.title('Training and Validation Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()

    # Loss plot
    plt.subplot(1, 2, 2)
    plt.plot(epochs, loss, 'b', label='Training loss')
    if val_loss:
        plt.plot(epochs, val_loss, 'r', label='Validation loss')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    logger.info(f"Saved training history plot to {save_path}")

def main():
    parser = argparse.ArgumentParser(description="Train the SAMBUT model.")
    parser.add_argument('--data_dir', type=str, required=True, help="Path to processed data directory.")
    parser.add_argument('--epochs', type=int, default=NUM_EPOCHS, help="Number of training epochs.")
    parser.add_argument('--batch_size', type=int, default=BATCH_SIZE, help="Batch size.")
    parser.add_argument('--checkpoint_dir', type=str, default=CHECKPOINTS_DIR, help="Directory to save checkpoints.")
    args = parser.parse_args()

    os.makedirs(args.checkpoint_dir, exist_ok=True)
    os.makedirs(LOGS_DIR, exist_ok=True)

    # Load data
    logger.info(f"Loading data from {args.data_dir}...")
    from pipeline.preprocessor import Preprocessor
    preprocessor = Preprocessor()
    data = preprocessor.prepare_training_data(args.data_dir)
    X_train, y_train = data['X_train'], data['y_train']
    X_val, y_val = data['X_val'], data['y_val']
    
    # Save fitted scaler for inference
    scaler_path = os.path.join(args.checkpoint_dir, 'scaler.joblib')
    preprocessor.save_scaler(scaler_path)
    logger.info(f"Saved fitted scaler to {scaler_path}")
    
    logger.info(f"X_train shape: {X_train.shape}, y_train shape: {y_train.shape}")
    logger.info(f"X_val shape: {X_val.shape}, y_val shape: {y_val.shape}")

    # Build model
    input_shape = (SEQUENCE_LENGTH, TOTAL_FEATURE_DIM)
    model = build_model(input_shape, NUM_CLASSES)
    
    model.compile(
        optimizer=Adam(learning_rate=LEARNING_RATE),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    # Callbacks
    best_model_path = os.path.join(args.checkpoint_dir, 'best_model.keras')
    callbacks = [
        EarlyStopping(monitor='val_loss', patience=EARLY_STOPPING_PATIENCE, restore_best_weights=True, verbose=1),
        ModelCheckpoint(filepath=best_model_path, monitor='val_loss', save_best_only=True, verbose=1),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6, verbose=1),
        TensorBoard(log_dir=os.path.join(LOGS_DIR, 'tensorboard'))
    ]

    # Train
    logger.info("Starting training...")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=callbacks,
        verbose=1
    )

    # Final metrics
    val_loss, val_acc = model.evaluate(X_val, y_val, verbose=0)
    logger.info(f"Final Validation Loss: {val_loss:.4f}, Validation Accuracy: {val_acc:.4f}")

    # Plot history
    plot_path = os.path.join(LOGS_DIR, 'training_history.png')
    plot_history(history, plot_path)

    # Save final models
    final_keras_path = os.path.join(args.checkpoint_dir, 'final_model.keras')
    final_savedmodel_path = os.path.join(args.checkpoint_dir, 'final_model')
    
    model.save(final_keras_path)
    model.save(final_savedmodel_path)
    
    logger.info(f"Saved final Keras model to {final_keras_path}")
    logger.info(f"Saved final SavedModel to {final_savedmodel_path}")
    logger.info("Training complete.")

if __name__ == "__main__":
    main()
