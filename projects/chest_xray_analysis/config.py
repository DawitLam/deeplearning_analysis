"""
Configuration file for Chest X-Ray Pneumonia Detection
"""

import torch
import os

class Config:
    # Data Configuration
    DATA_ROOT = "/content/chest-xray-pneumonia"  # Default for Colab
    KAGGLE_DATA_ROOT = "/kaggle/input/chest-xray-pneumonia"  # Kaggle path
    
    # Model Configuration
    MODEL_NAME = "resnet50"
    NUM_CLASSES = 2
    PRETRAINED = True
    
    # Training Configuration
    BATCH_SIZE = 32
    LEARNING_RATE = 0.001
    NUM_EPOCHS = 20
    WEIGHT_DECAY = 1e-4
    
    # Image Configuration
    IMG_SIZE = 224
    MEAN = [0.485, 0.456, 0.406]  # ImageNet normalization
    STD = [0.229, 0.224, 0.225]
    
    # Training Settings
    PATIENCE = 5  # Early stopping patience
    SAVE_BEST_MODEL = True
    MODEL_SAVE_PATH = "best_chest_xray_model.pth"
    
    # Device Configuration
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    NUM_WORKERS = 2
    
    # Class Weights (for imbalanced dataset)
    CLASS_WEIGHTS = [1.0, 2.0]  # Normal, Pneumonia
    
    # Validation Split
    VAL_SPLIT = 0.2
    TEST_SPLIT = 0.1
    
    # Cloud Platform Detection
    @staticmethod
    def detect_platform():
        if "COLAB_GPU" in os.environ:
            return "colab"
        elif "KAGGLE_URL_BASE" in os.environ:
            return "kaggle"
        else:
            return "local"
    
    @staticmethod
    def get_data_path():
        platform = Config.detect_platform()
        if platform == "colab":
            return Config.DATA_ROOT
        elif platform == "kaggle":
            return Config.KAGGLE_DATA_ROOT
        else:
            return "./data"  # Local development
    
    # Experiment Tracking
    WANDB_PROJECT = "chest-xray-pneumonia"
    WANDB_ENTITY = None  # Your wandb username
    
    # Augmentation Settings
    TRAIN_AUGMENTATION = True
    AUGMENTATION_PROBABILITY = 0.5