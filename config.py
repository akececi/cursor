"""
Configuration file for Crystal Image Classification System
Adjust these parameters to customize training and model behavior
"""

import torch

class Config:
    """Configuration class for crystal image classification"""
    
    # Data paths
    DATA_DIR = 'DATA'
    TEST_DATA_DIR = 'TEST_DATA'
    
    # Class mapping from folder names to class indices
    CLASS_MAPPING = {'01': 0, '3': 1, '4': 2, '7': 3, '8': 4}
    NUM_CLASSES = 5
    
    # Data preprocessing
    IMAGE_SIZE = 224
    TRAIN_RATIO = 0.7
    VAL_RATIO = 0.15
    TEST_RATIO = 0.15  # This is for reference, test data is separate
    
    # Training parameters
    BATCH_SIZE = 32
    EPOCHS = 30
    LEARNING_RATE = 1e-4
    WEIGHT_DECAY = 1e-4
    
    # Model-specific learning rates
    VIT_LR = 1e-4
    EFFICIENTNET_LR = 1e-4
    CONVNEXT_LR = 1e-4
    
    # Model configurations
    VIT_MODEL_NAME = 'vit_base_patch16_224'
    EFFICIENTNET_SIZE = 's'  # Options: 's', 'm', 'l'
    CONVNEXT_MODEL_NAME = 'convnext_base'
    
    # Training settings
    NUM_WORKERS = 4
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Augmentation parameters
    ROTATION_LIMIT = 360
    BRIGHTNESS_LIMIT = 0.3
    CONTRAST_LIMIT = 0.3
    GAUSSIAN_BLUR_LIMIT = (1, 3)
    GAUSSIAN_NOISE_LIMIT = (10.0, 50.0)
    
    # Normalization (ImageNet statistics)
    MEAN = [0.485, 0.456, 0.406]
    STD = [0.229, 0.224, 0.225]
    
    # Histogram equalization parameters
    CLAHE_CLIP_LIMIT = 2.0
    CLAHE_TILE_GRID_SIZE = (8, 8)
    
    # Bilateral filter parameters for noise reduction
    BILATERAL_D = 9
    BILATERAL_SIGMA_COLOR = 75
    BILATERAL_SIGMA_SPACE = 75
    
    # Scheduler parameters
    SCHEDULER_T_MAX = EPOCHS
    
    # Ensemble weights (can be customized based on individual model performance)
    ENSEMBLE_WEIGHTS = None  # If None, equal weights will be used
    
    # Save paths
    MODEL_SAVE_PATH = 'best_{}_crystal.pth'
    PLOT_SAVE_PATH = '{}_training_history.png'
    CONFUSION_MATRIX_SAVE_PATH = '{}_confusion_matrix.png'
    PERFORMANCE_REPORT_PATH = 'crystal_classification_performance_report.csv'
    
    # Evaluation settings
    CLASS_NAMES = ['Class 0', 'Class 1', 'Class 2', 'Class 3', 'Class 4']
    
    # Advanced training options
    USE_MIXED_PRECISION = False  # Set to True if you have a compatible GPU
    GRADIENT_CLIPPING = False
    GRADIENT_CLIP_VALUE = 1.0
    
    # Early stopping
    EARLY_STOPPING = True
    EARLY_STOPPING_PATIENCE = 10
    EARLY_STOPPING_MIN_DELTA = 0.001
    
    # Model ensemble settings
    ENSEMBLE_MODELS = ['vit', 'efficientnet', 'convnext']
    
    # Data loading optimizations
    PIN_MEMORY = True if torch.cuda.is_available() else False
    PERSISTENT_WORKERS = True
    
    @classmethod
    def print_config(cls):
        """Print current configuration"""
        print("="*60)
        print("CRYSTAL CLASSIFICATION SYSTEM CONFIGURATION")
        print("="*60)
        print(f"Device: {cls.DEVICE}")
        print(f"Number of classes: {cls.NUM_CLASSES}")
        print(f"Image size: {cls.IMAGE_SIZE}")
        print(f"Batch size: {cls.BATCH_SIZE}")
        print(f"Epochs: {cls.EPOCHS}")
        print(f"Learning rate: {cls.LEARNING_RATE}")
        print(f"Data splits: Train {cls.TRAIN_RATIO}, Val {cls.VAL_RATIO}")
        print(f"Models: {', '.join(cls.ENSEMBLE_MODELS)}")
        print("="*60)

# Alternative configurations for different scenarios
class QuickTestConfig(Config):
    """Quick test configuration with reduced parameters"""
    EPOCHS = 5
    BATCH_SIZE = 16
    IMAGE_SIZE = 128

class HighPerformanceConfig(Config):
    """High performance configuration for better accuracy"""
    EPOCHS = 100
    BATCH_SIZE = 64
    IMAGE_SIZE = 384
    VIT_MODEL_NAME = 'vit_large_patch16_224'
    EFFICIENTNET_SIZE = 'l'
    CONVNEXT_MODEL_NAME = 'convnext_large'

class ProductionConfig(Config):
    """Production configuration optimized for inference speed"""
    IMAGE_SIZE = 224
    BATCH_SIZE = 128
    VIT_MODEL_NAME = 'vit_small_patch16_224'
    EFFICIENTNET_SIZE = 's'
    CONVNEXT_MODEL_NAME = 'convnext_small' 