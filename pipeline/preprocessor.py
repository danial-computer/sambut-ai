import os
import numpy as np
import logging
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupShuffleSplit
import joblib

from config import SEQUENCE_LENGTH, INTENT_CLASSES, TOTAL_FEATURE_DIM, CHECKPOINTS_DIR

logger = logging.getLogger(__name__)


def pad_or_truncate(sequence: np.ndarray, target_length: int = SEQUENCE_LENGTH) -> np.ndarray:
    """
    Pad with zeros or truncate a sequence to a fixed target length.
    
    Module-level convenience function.
    
    Args:
        sequence: Array of shape (T, feature_dim)
        target_length: Desired sequence length.
        
    Returns:
        Array of shape (target_length, feature_dim)
    """
    T, D = sequence.shape
    if T == target_length:
        return sequence
    elif T > target_length:
        return sequence[:target_length, :]
    else:
        padding = np.full((target_length - T, D), -99.0)
        return np.vstack([sequence, padding])


def prepare_training_data(data_dir: str, val_ratio: float = 0.15, test_ratio: float = 0.15) -> dict:
    """
    Module-level convenience function for the full preprocessing pipeline.
    
    Args:
        data_dir: Path to directory with intent subdirectories containing .npy files.
        val_ratio: Fraction for validation set.
        test_ratio: Fraction for test set.
        
    Returns:
        Dictionary with X_train, y_train, X_val, y_val, X_test, y_test.
    """
    preprocessor = Preprocessor()
    return preprocessor.prepare_training_data(data_dir, val_ratio, test_ratio)


class Preprocessor:
    def __init__(self):
        self.scaler = StandardScaler()
        
    def load_dataset(self, data_dir: str):
        """Loads .npy files, returns X, y, signer_ids"""
        X, y, signer_ids = [], [], []
        
        for label_idx, intent in enumerate(INTENT_CLASSES):
            intent_dir = os.path.join(data_dir, intent)
            if not os.path.isdir(intent_dir): continue
                
            for file in os.listdir(intent_dir):
                if file.endswith(".npy"):
                    file_path = os.path.join(intent_dir, file)
                    sequence = np.load(file_path)
                    
                    X.append(sequence)
                    y.append(label_idx)
                    
                    # File format: {signer_id}_sample_{idx}.npy or {signer_id}_sample_{idx}_aug_{i}.npy
                    signer_id = file.split("_")[0]
                    signer_ids.append(signer_id)
                    
        return X, np.array(y), np.array(signer_ids)
        
    def pad_or_truncate(self, sequence: np.ndarray, target_length: int = SEQUENCE_LENGTH) -> np.ndarray:
        """Pads with zeros or truncates sequence to target_length"""
        T, D = sequence.shape
        if T == target_length:
            return sequence
        elif T > target_length:
            return sequence[:target_length, :]
        else:
            padding = np.full((target_length - T, D), -99.0)
            return np.vstack([sequence, padding])
            
    def normalize_features(self, X_train: np.ndarray, X_val: np.ndarray = None, X_test: np.ndarray = None):
        """Fits scaler on train, transforms train, val, test. Preserves padding frames."""
        PADDING_VALUE = -99.0
        N_train, T, D = X_train.shape
        X_train_flat = X_train.reshape(-1, D)
        
        # Create mask for real (non-padding) frames
        is_real = ~np.all(X_train_flat == PADDING_VALUE, axis=1)
        
        # Fit scaler only on real frames
        self.scaler.fit(X_train_flat[is_real])
        
        # Scale all datasets, preserving padding
        def scale_with_padding(X):
            N = X.shape[0]
            X_flat = X.reshape(-1, D)
            is_real_mask = ~np.all(X_flat == PADDING_VALUE, axis=1)
            X_scaled = np.full_like(X_flat, PADDING_VALUE)
            if np.any(is_real_mask):
                X_scaled[is_real_mask] = self.scaler.transform(X_flat[is_real_mask])
            return X_scaled.reshape(N, T, D)
        
        result = {'train': scale_with_padding(X_train)}
        
        if X_val is not None:
            result['val'] = scale_with_padding(X_val)
            
        if X_test is not None:
            result['test'] = scale_with_padding(X_test)
            
        return result
        
    def create_splits(self, X: np.ndarray, y: np.ndarray, groups: np.ndarray, val_ratio: float = 0.15, test_ratio: float = 0.15):
        """Group split by signer_id"""
        gss = GroupShuffleSplit(n_splits=1, test_size=val_ratio + test_ratio, random_state=42)
        train_idx, temp_idx = next(gss.split(X, y, groups))
        
        X_train, y_train, groups_train = X[train_idx], y[train_idx], groups[train_idx]
        X_temp, y_temp, groups_temp = X[temp_idx], y[temp_idx], groups[temp_idx]
        
        # Split temp into val and test
        test_size_relative = test_ratio / (val_ratio + test_ratio)
        gss_temp = GroupShuffleSplit(n_splits=1, test_size=test_size_relative, random_state=42)
        val_idx, test_idx = next(gss_temp.split(X_temp, y_temp, groups_temp))
        
        X_val, y_val = X_temp[val_idx], y_temp[val_idx]
        X_test, y_test = X_temp[test_idx], y_temp[test_idx]
        
        return (X_train, y_train), (X_val, y_val), (X_test, y_test)
        
    def prepare_training_data(self, data_dir: str, val_ratio: float = 0.15, test_ratio: float = 0.15):
        """Full pipeline"""
        logger.info("Loading dataset...")
        X_list, y, signer_ids = self.load_dataset(data_dir)
        
        logger.info("Padding/truncating sequences...")
        X_padded = np.array([self.pad_or_truncate(seq) for seq in X_list])
        
        logger.info("Creating splits...")
        (X_train, y_train), (X_val, y_val), (X_test, y_test) = self.create_splits(
            X_padded, y, signer_ids, val_ratio, test_ratio
        )
        
        logger.info("Normalizing features...")
        scaled_X = self.normalize_features(X_train, X_val, X_test)
        
        # Save scaler for inference use
        scaler_path = os.path.join(str(CHECKPOINTS_DIR), 'scaler.joblib')
        os.makedirs(os.path.dirname(scaler_path), exist_ok=True)
        self.save_scaler(scaler_path)
        logger.info(f"Scaler saved to {scaler_path}")
        
        return {
            'X_train': scaled_X['train'], 'y_train': y_train,
            'X_val': scaled_X['val'], 'y_val': y_val,
            'X_test': scaled_X['test'], 'y_test': y_test
        }
        
    def save_scaler(self, path: str):
        joblib.dump(self.scaler, path)
        
    def load_scaler(self, path: str):
        self.scaler = joblib.load(path)
