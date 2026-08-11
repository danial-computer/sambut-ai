"""
Data augmentation for BISINDO landmark sequences.
Provides both individual augmentation functions and a batch processor.

Usage:
    python -m data_collector.augment --data_dir data/raw --output_dir data/augmented --factor 3
"""

import os
import argparse
import numpy as np
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def horizontal_flip(sequence: np.ndarray) -> np.ndarray:
    """
    Flip the x-coordinates of all landmarks (mirror gesture).
    
    In our feature vector, coordinates are stored as [x, y, z, x, y, z, ...].
    We negate every x-coordinate AND swap left/right hand landmark blocks
    to maintain anatomical correctness.
    
    Feature layout per frame:
        [0:63]   Left hand  (21 landmarks × 3 coords)
        [63:126] Right hand (21 landmarks × 3 coords)
        [126:201] Pose       (25 landmarks × 3 coords)
        [201:261] Face       (20 landmarks × 3 coords)
    
    Args:
        sequence: Array of shape (T, feature_dim)
        
    Returns:
        Flipped sequence with same shape.
    """
    flipped = sequence.copy()
    
    # 1. Swap left hand (0:63) and right hand (63:126) blocks
    left_hand = flipped[:, 0:63].copy()
    right_hand = flipped[:, 63:126].copy()
    flipped[:, 0:63] = right_hand
    flipped[:, 63:126] = left_hand
    
    # 2. Negate all x-coordinates (indices 0, 3, 6, ...) for non-zero landmarks
    for i in range(0, flipped.shape[1], 3):
        mask = flipped[:, i] != 0
        flipped[mask, i] = -flipped[mask, i]
    
    return flipped


def add_gaussian_noise(sequence: np.ndarray, std: float = 0.01) -> np.ndarray:
    """
    Add Gaussian noise to landmark coordinates.
    Only applies noise where landmarks are detected (non-zero).
    
    Args:
        sequence: Array of shape (T, feature_dim)
        std: Standard deviation of the noise.
        
    Returns:
        Noisy sequence with same shape.
    """
    noisy = sequence.copy()
    noise = np.random.normal(0, std, noisy.shape)
    mask = noisy != 0
    noisy[mask] += noise[mask]
    return noisy


def temporal_jitter(sequence: np.ndarray) -> np.ndarray:
    """
    Randomly duplicate or skip frames to simulate temporal variation.
    Maintains the same sequence length.
    
    Args:
        sequence: Array of shape (T, feature_dim)
        
    Returns:
        Jittered sequence with same shape.
    """
    T = sequence.shape[0]
    indices = np.sort(np.random.choice(T, T, replace=True))
    return sequence[indices]


def speed_variation(sequence: np.ndarray, factor: float = None) -> np.ndarray:
    """
    Stretch or compress the sequence temporally.
    Interpolates to maintain original length.
    
    Args:
        sequence: Array of shape (T, feature_dim)
        factor: Speed factor. >1 = faster, <1 = slower. 
                If None, randomly chosen between 0.8 and 1.2.
    
    Returns:
        Speed-varied sequence with same shape.
    """
    if factor is None:
        factor = np.random.uniform(0.8, 1.2)
    
    T, D = sequence.shape
    new_T = int(T * factor)
    if new_T < 2:
        new_T = 2
    
    # Create new indices
    old_indices = np.linspace(0, T - 1, new_T)
    new_indices = np.linspace(0, T - 1, T)
    
    result = np.zeros_like(sequence)
    for d in range(D):
        result[:, d] = np.interp(new_indices, old_indices, 
                                  np.interp(old_indices, np.arange(T), sequence[:, d]))
    return result


def augment_sequence(sequence: np.ndarray) -> np.ndarray:
    """
    Apply a random combination of augmentations to a landmark sequence.
    
    Randomly applies:
    - Gaussian noise (always)
    - Temporal jitter (50% chance)
    - Horizontal flip (30% chance)
    - Speed variation (30% chance)
    
    Args:
        sequence: Array of shape (T, feature_dim)
        
    Returns:
        Augmented sequence with same shape.
    """
    aug = sequence.copy()
    
    # Always add noise
    aug = add_gaussian_noise(aug, std=0.01)
    
    # 50% temporal jitter
    if np.random.rand() > 0.5:
        aug = temporal_jitter(aug)
    
    # 30% horizontal flip
    if np.random.rand() > 0.7:
        aug = horizontal_flip(aug)
    
    # 30% speed variation
    if np.random.rand() > 0.7:
        aug = speed_variation(aug)
    
    return aug


def process_directory(data_dir: str, output_dir: str, factor: int):
    """
    Augment all .npy files in data_dir and save to output_dir.
    
    Args:
        data_dir: Source directory with intent subdirectories.
        output_dir: Destination directory for augmented data.
        factor: Number of augmented copies per original sample.
    """
    logger.info(f"Augmenting data from {data_dir} to {output_dir} with factor {factor}")
    
    total_original = 0
    total_augmented = 0
    
    for intent in os.listdir(data_dir):
        intent_dir = os.path.join(data_dir, intent)
        if not os.path.isdir(intent_dir):
            continue
        
        out_intent_dir = os.path.join(output_dir, intent)
        os.makedirs(out_intent_dir, exist_ok=True)
        
        files = [f for f in os.listdir(intent_dir) if f.endswith(".npy")]
        logger.info(f"Processing {intent}: {len(files)} samples × {factor} augmentations")
        
        for file in files:
            file_path = os.path.join(intent_dir, file)
            sequence = np.load(file_path)
            total_original += 1
            
            # Copy original to output
            np.save(os.path.join(out_intent_dir, file), sequence)
            
            # Generate augmented versions
            for i in range(factor):
                aug_seq = augment_sequence(sequence)
                base_name = os.path.splitext(file)[0]
                aug_file_path = os.path.join(out_intent_dir, f"{base_name}_aug_{i}.npy")
                np.save(aug_file_path, aug_seq)
                total_augmented += 1
    
    logger.info(f"Done! {total_original} originals → {total_original + total_augmented} total samples")


def main():
    parser = argparse.ArgumentParser(description="Augment BISINDO landmark data")
    parser.add_argument("--data_dir", type=str, required=True, help="Raw data directory")
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory")
    parser.add_argument("--factor", type=int, default=3, help="Augmented copies per sample")
    
    args = parser.parse_args()
    process_directory(args.data_dir, args.output_dir, args.factor)


if __name__ == "__main__":
    main()
