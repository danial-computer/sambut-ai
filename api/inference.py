import numpy as np
import difflib
import random
import logging
from config import (
    INTENT_CLASSES,
    NUM_CLASSES,
    UNKNOWN_LABEL,
    CONFIDENCE_THRESHOLD,
    TOTAL_FEATURE_DIM,
    SEQUENCE_LENGTH,
    SPEECH_INTENT_KEYWORDS
)

logger = logging.getLogger(__name__)

class SignLanguageInference:
    def __init__(self, model_path: str | None = None):
        self.model_path = model_path
        self.model = None
        if model_path:
            try:
                import keras
                self.model = keras.models.load_model(model_path)
                logger.info(f"Model loaded successfully from {model_path}")
            except Exception as e:
                logger.error(f"Failed to load model from {model_path}: {e}")
                self.model = None
        else:
            logger.warning("No model path provided. Operating in mock mode.")

    def is_ready(self) -> bool:
        return self.model is not None

    def predict(self, landmark_sequence: np.ndarray) -> tuple[str, float, bool]:
        if self.model is None:
            # Mock mode
            intent = random.choice(INTENT_CLASSES)
            confidence = random.uniform(0.5, 1.0)
            is_reliable = confidence >= CONFIDENCE_THRESHOLD
            return intent, confidence, is_reliable

        try:
            if landmark_sequence.shape != (SEQUENCE_LENGTH, TOTAL_FEATURE_DIM):
                raise ValueError(f"Expected shape ({SEQUENCE_LENGTH}, {TOTAL_FEATURE_DIM}), got {landmark_sequence.shape}")
            
            input_data = np.expand_dims(landmark_sequence, axis=0)
            predictions = self.model.predict(input_data)[0]
            
            max_idx = np.argmax(predictions)
            confidence = float(predictions[max_idx])
            
            if confidence >= CONFIDENCE_THRESHOLD:
                intent = INTENT_CLASSES[max_idx]
                is_reliable = True
            else:
                intent = UNKNOWN_LABEL
                is_reliable = False
                
            return intent, confidence, is_reliable
        except Exception as e:
            logger.error(f"Prediction failed: {e}")
            return UNKNOWN_LABEL, 0.0, False

class SpeechIntentParser:
    def __init__(self):
        self.keyword_maps = SPEECH_INTENT_KEYWORDS

    def parse(self, text: str) -> tuple[str, float, list[str]]:
        text_lower = text.lower()
        words = text_lower.split()
        
        best_intent = UNKNOWN_LABEL
        best_confidence = 0.0
        best_matched_keywords = []
        
        for intent, keywords in self.keyword_maps.items():
            matched = []
            for keyword in keywords:
                keyword_lower = keyword.lower()
                if keyword_lower in text_lower:
                    matched.append(keyword)
                else:
                    for word in words:
                        if difflib.SequenceMatcher(None, keyword_lower, word).ratio() >= 0.8:
                            matched.append(keyword)
                            break
            
            if not keywords:
                continue
                
            confidence = len(matched) / len(keywords)
            confidence = min(confidence, 1.0)
            
            if confidence > best_confidence:
                best_confidence = confidence
                best_intent = intent
                best_matched_keywords = matched
                
        if best_confidence == 0.0:
            return UNKNOWN_LABEL, 0.0, []
            
        return best_intent, best_confidence, best_matched_keywords
