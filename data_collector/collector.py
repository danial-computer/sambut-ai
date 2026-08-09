import os
import cv2
import time
import argparse
import numpy as np
import logging

from config import (
    INTENT_CLASSES, SEQUENCE_LENGTH, RAW_DATA_DIR, 
    COLLECTION_FPS, COLLECTION_COUNTDOWN_SEC, COLLECTION_RECORD_SEC,
    SAMPLES_PER_INTENT
)
from pipeline.landmark_extractor import LandmarkExtractor

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def record_intent(intent: str, signer_id: str, num_samples: int = SAMPLES_PER_INTENT):
    logger.info(f"Starting recording for intent '{intent}' by signer '{signer_id}'")
    
    out_dir = os.path.join(RAW_DATA_DIR, intent)
    os.makedirs(out_dir, exist_ok=True)
    
    # Check existing samples
    existing_samples = [f for f in os.listdir(out_dir) if f.startswith(f"{signer_id}_sample_") and f.endswith(".npy")]
    start_idx = len(existing_samples)
    
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FPS, COLLECTION_FPS)
    
    with LandmarkExtractor() as extractor:
        for i in range(start_idx, start_idx + num_samples):
            # Countdown
            for c in range(COLLECTION_COUNTDOWN_SEC, 0, -1):
                ret, frame = cap.read()
                if not ret: continue
                cv2.putText(frame, f"Intent: {intent} | Starting in {c}s", (10, 50), 
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                cv2.imshow('Collector', frame)
                cv2.waitKey(1000)
                
            frames_to_process = []
            logger.info(f"Recording sample {i} for '{intent}'...")
            
            # Record frames
            while len(frames_to_process) < SEQUENCE_LENGTH:
                ret, frame = cap.read()
                if not ret: break
                
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames_to_process.append(rgb_frame)
                
                # Visual feedback
                display_frame = frame.copy()
                cv2.putText(display_frame, f"Recording {intent} ({len(frames_to_process)}/{SEQUENCE_LENGTH})", 
                            (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                cv2.imshow('Collector', display_frame)
                cv2.waitKey(1)
            
            if len(frames_to_process) == SEQUENCE_LENGTH:
                sequence_features = extractor.extract_sequence(frames_to_process)
                save_path = os.path.join(out_dir, f"{signer_id}_sample_{i}.npy")
                np.save(save_path, sequence_features)
                logger.info(f"Saved {save_path}")
            else:
                logger.warning(f"Failed to record {SEQUENCE_LENGTH} frames.")
                
            time.sleep(1) # Pause between samples
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                logger.info("Quitting early.")
                break
                
    cap.release()
    cv2.destroyAllWindows()

def main():
    parser = argparse.ArgumentParser(description="SAMBUT Data Collector")
    parser.add_argument("--intent", type=str, choices=INTENT_CLASSES + ["ALL"], default="YA", help="Intent to record")
    parser.add_argument("--signer_id", type=str, required=True, help="ID of the signer")
    parser.add_argument("--samples", type=int, default=SAMPLES_PER_INTENT, help="Number of samples to record")
    
    args = parser.parse_args()
    
    if args.intent == "ALL":
        for intent in INTENT_CLASSES:
            record_intent(intent, args.signer_id, args.samples)
    else:
        record_intent(args.intent, args.signer_id, args.samples)

if __name__ == "__main__":
    main()
