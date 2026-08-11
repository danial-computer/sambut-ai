"""
LSTM Classifier model for SAMBUT.
"""
import tensorflow as tf
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import LSTM, Dense, Dropout, Bidirectional, BatchNormalization, Masking, Input
from config import (
    TOTAL_FEATURE_DIM,
    SEQUENCE_LENGTH,
    LSTM_HIDDEN_SIZE,
    LSTM_DROPOUT,
    DENSE_HIDDEN_SIZE,
    UNKNOWN_LABEL
)
import numpy as np
import logging

logger = logging.getLogger(__name__)

def build_model(input_shape, num_classes):
    """
    Builds the Bidirectional LSTM model for sign language recognition.
    
    Args:
        input_shape (tuple): The shape of the input sequence (SEQUENCE_LENGTH, TOTAL_FEATURE_DIM).
        num_classes (int): Number of output classes (intents).
        
    Returns:
        tf.keras.Model: The compiled or uncompiled Keras model.
    """
    model = Sequential([
        Input(shape=input_shape),
        Masking(mask_value=-99.0),
        Bidirectional(LSTM(LSTM_HIDDEN_SIZE, return_sequences=True, dropout=LSTM_DROPOUT)),
        Bidirectional(LSTM(LSTM_HIDDEN_SIZE, return_sequences=False, dropout=LSTM_DROPOUT)),
        Dense(DENSE_HIDDEN_SIZE, activation='relu'),
        BatchNormalization(),
        Dropout(LSTM_DROPOUT),
        Dense(num_classes, activation='softmax')
    ])
    
    model.summary(print_fn=logger.info)
    return model

def predict_with_confidence(model, sequence, threshold):
    """
    Predicts the intent from a given sequence with a confidence threshold.
    
    Args:
        model (tf.keras.Model): The trained model.
        sequence (np.ndarray): Preprocessed sequence of shape (1, SEQUENCE_LENGTH, TOTAL_FEATURE_DIM).
        threshold (float): Confidence threshold.
        
    Returns:
        tuple: (predicted_intent: str, confidence: float, is_reliable: bool)
    """
    from config import IDX_TO_INTENT  # Import here to avoid circular imports if any
    
    # Add batch dimension if needed
    if sequence.ndim == 2:
        sequence = np.expand_dims(sequence, axis=0)
    
    predictions = model.predict(sequence, verbose=0)
    max_prob = float(np.max(predictions))
    predicted_idx = int(np.argmax(predictions))
    
    is_reliable = max_prob >= threshold
    
    if is_reliable:
        predicted_intent = IDX_TO_INTENT.get(predicted_idx, UNKNOWN_LABEL)
    else:
        predicted_intent = UNKNOWN_LABEL
        
    return predicted_intent, max_prob, is_reliable

def load_trained_model(checkpoint_path):
    """
    Loads a trained Keras model from the specified checkpoint path.
    
    Args:
        checkpoint_path (str): Path to the saved model (.keras or SavedModel).
        
    Returns:
        tf.keras.Model: The loaded model.
    """
    logger.info(f"Loading model from {checkpoint_path}")
    return load_model(checkpoint_path)
