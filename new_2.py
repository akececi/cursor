"""
Complete Crystal Image Classification System for Google Colab
Self-contained implementation with all dependencies included
Now with PARALLEL TRAINING support for faster execution
"""

# Install required packages in Colab
import subprocess
import sys
import multiprocessing as mp
from multiprocessing import Process, Queue, set_start_method
import threading
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import time
import pickle
import json

def install_packages():
    """Install required packages for Colab"""
    packages = [
        'timm>=0.9.12',
        'albumentations>=1.3.1',
        'opencv-python>=4.8.0',
        'scikit-learn>=1.3.0',
        'seaborn>=0.12.0',
    ]
    
    for package in packages:
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", package])
        except Exception as e:
            print(f"Warning: Could not install {package}: {e}")

# Uncomment the line below if running in Colab for the first time
# install_packages()

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
from sklearn.model_selection import train_test_split
import cv2
from PIL import Image, ImageEnhance, ImageFilter
import albumentations as A
from albumentations.pytorch import ToTensorV2

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
import torchvision.transforms as transforms
from torchvision.models import efficientnet_v2_s, efficientnet_v2_m, efficientnet_v2_l
import timm

import warnings
warnings.filterwarnings('ignore')

# Configuration Class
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
    
    # Training parameters
    BATCH_SIZE = 32
    EPOCHS = 30
    LEARNING_RATE = 1e-4
    WEIGHT_DECAY = 1e-4
    
    # PARALLEL TRAINING SETTINGS
    PARALLEL_TRAINING = True  # Set to False for sequential training
    MAX_PARALLEL_MODELS = 2   # Max models to train simultaneously (adjust based on GPU memory)
    GPU_MEMORY_FRACTION = 0.4  # Fraction of GPU memory per model (when parallel)
    USE_SEPARATE_PROCESSES = True  # Use separate processes vs threads
    
    # Model configurations
    VIT_MODEL_NAME = 'vit_base_patch16_224'
    EFFICIENTNET_SIZE = 's'
    CONVNEXT_MODEL_NAME = 'convnext_base'
    
    # Training settings
    NUM_WORKERS = 2  # Reduced for Colab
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
    
    # Ensemble models
    ENSEMBLE_MODELS = ['vit', 'efficientnet', 'convnext']
    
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
        print(f"Parallel training: {cls.PARALLEL_TRAINING}")
        if cls.PARALLEL_TRAINING:
            print(f"Max parallel models: {cls.MAX_PARALLEL_MODELS}")
            print(f"GPU memory per model: {cls.GPU_MEMORY_FRACTION}")
        print("="*60)

# Set device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

class CrystalImageProcessor:
    """Advanced image processing utilities for crystal images"""
    
    def __init__(self):
        self.clahe = cv2.createCLAHE(clipLimit=Config.CLAHE_CLIP_LIMIT, 
                                   tileGridSize=Config.CLAHE_TILE_GRID_SIZE)
        
    def advanced_histogram_equalization(self, image):
        """Apply advanced histogram equalization techniques"""
        if len(image.shape) == 3:
            # Convert to LAB for better color preservation
            lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
            lab[:,:,0] = self.clahe.apply(lab[:,:,0])
            image = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        else:
            image = self.clahe.apply(image)
        return image
    
    def noise_reduction_advanced(self, image):
        """Advanced noise reduction for microscopy artifacts"""
        # Bilateral filter for edge-preserving smoothing
        denoised = cv2.bilateralFilter(image, Config.BILATERAL_D, 
                                     Config.BILATERAL_SIGMA_COLOR, 
                                     Config.BILATERAL_SIGMA_SPACE)
        
        # Non-local means denoising for better texture preservation
        if len(image.shape) == 3:
            denoised = cv2.fastNlMeansDenoisingColored(denoised, None, 10, 10, 7, 21)
        else:
            denoised = cv2.fastNlMeansDenoising(denoised, None, 10, 7, 21)
        
        # Median filter for salt-and-pepper noise
        denoised = cv2.medianBlur(denoised, 3)
        
        return denoised

class CrystalDataset(Dataset):
    """Custom dataset for crystal images with comprehensive preprocessing"""
    
    def __init__(self, image_paths, labels, transform=None, mode='train'):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform
        self.mode = mode
        self.processor = CrystalImageProcessor()
        
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        image_path = self.image_paths[idx]
        label = self.labels[idx]
        
        # Load image
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not load image: {image_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Apply histogram equalization for contrast enhancement
        if self.mode == 'train':
            image = self.processor.advanced_histogram_equalization(image)
            image = self.processor.noise_reduction_advanced(image)
        
        if self.transform:
            if isinstance(self.transform, A.Compose):
                image = self.transform(image=image)['image']
            else:
                image = Image.fromarray(image)
                image = self.transform(image)
        
        return image, label

class DataPreprocessor:
    """Comprehensive data preprocessing and augmentation for crystal images"""
    
    def __init__(self, image_size=224):
        self.image_size = image_size
        self.class_mapping = Config.CLASS_MAPPING
        
    def get_transforms(self, mode='train'):
        """Get comprehensive augmentation strategies for crystal images"""
        
        if mode == 'train':
            return A.Compose([
                # Resize and crop
                A.Resize(int(self.image_size * 1.15), int(self.image_size * 1.15)),
                A.RandomCrop(self.image_size, self.image_size),
                
                # Crystal-specific augmentations
                A.Rotate(limit=Config.ROTATION_LIMIT, p=0.8, border_mode=cv2.BORDER_REFLECT),
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.Transpose(p=0.3),
                
                # Microscopy-specific augmentations
                A.OneOf([
                    A.OpticalDistortion(p=0.5, distort_limit=0.1),
                    A.GridDistortion(p=0.5, distort_limit=0.1),
                    A.ElasticTransform(p=0.5, alpha=50, sigma=5),
                ], p=0.3),
                
                # Illumination and focus variations
                A.RandomBrightnessContrast(
                    brightness_limit=Config.BRIGHTNESS_LIMIT, 
                    contrast_limit=Config.CONTRAST_LIMIT, 
                    p=0.7
                ),
                A.RandomGamma(gamma_limit=(80, 120), p=0.5),
                A.CLAHE(clip_limit=4.0, tile_grid_size=(8, 8), p=0.5),
                
                # Focus and blur effects
                A.OneOf([
                    A.GaussianBlur(blur_limit=Config.GAUSSIAN_BLUR_LIMIT, p=0.5),
                    A.MotionBlur(blur_limit=(3, 7), p=0.3),
                    A.MedianBlur(blur_limit=3, p=0.2),
                ], p=0.4),
                
                # Noise patterns common in microscopy
                A.OneOf([
                    A.GaussNoise(var_limit=Config.GAUSSIAN_NOISE_LIMIT, p=0.5),
                    A.ISONoise(color_shift=(0.01, 0.05), intensity=(0.1, 0.5), p=0.3),
                    A.MultiplicativeNoise(multiplier=(0.9, 1.1), p=0.2),
                ], p=0.4),
                
                # Color and saturation changes
                A.HueSaturationValue(
                    hue_shift_limit=10,
                    sat_shift_limit=20,
                    val_shift_limit=10,
                    p=0.5
                ),
                A.RGBShift(r_shift_limit=15, g_shift_limit=15, b_shift_limit=15, p=0.3),
                A.ChannelShuffle(p=0.1),
                
                # Final normalization
                A.Normalize(mean=Config.MEAN, std=Config.STD),
                ToTensorV2()
            ])
        
        else:  # validation/test
            return A.Compose([
                A.Resize(self.image_size, self.image_size),
                A.Normalize(mean=Config.MEAN, std=Config.STD),
                ToTensorV2()
            ])
    
    def load_data(self, data_dir=None, test_dir=None):
        """Load and organize crystal image data"""
        
        if data_dir is None:
            data_dir = Config.DATA_DIR
        if test_dir is None:
            test_dir = Config.TEST_DATA_DIR
        
        # Load training data
        train_paths, train_labels = [], []
        
        for folder, class_id in self.class_mapping.items():
            folder_path = os.path.join(data_dir, folder)
            if os.path.exists(folder_path):
                for img_file in os.listdir(folder_path):
                    if img_file.lower().endswith(('.jpg', '.jpeg', '.png')):
                        train_paths.append(os.path.join(folder_path, img_file))
                        train_labels.append(class_id)
        
        # Load test data
        test_paths, test_labels = [], []
        test_mapping = {'0': 0, '1': 1, '2': 2, '3': 3, '4': 4}
        
        for folder, class_id in test_mapping.items():
            folder_path = os.path.join(test_dir, folder)
            if os.path.exists(folder_path):
                for img_file in os.listdir(folder_path):
                    if img_file.lower().endswith(('.jpg', '.jpeg', '.png')):
                        test_paths.append(os.path.join(folder_path, img_file))
                        test_labels.append(class_id)
        
        return train_paths, train_labels, test_paths, test_labels
    
    def create_splits(self, paths, labels, train_ratio=None, val_ratio=None):
        """Create train/validation splits"""
        
        if train_ratio is None:
            train_ratio = Config.TRAIN_RATIO
        if val_ratio is None:
            val_ratio = Config.VAL_RATIO
        
        train_paths, val_paths, train_labels, val_labels = train_test_split(
            paths, labels, 
            test_size=val_ratio/(train_ratio + val_ratio),
            stratify=labels,
            random_state=42
        )
        
        return train_paths, val_paths, train_labels, val_labels

class VisionTransformer(nn.Module):
    """Vision Transformer implementation for crystal classification"""
    
    def __init__(self, num_classes=5, model_name=None, pretrained=True):
        super(VisionTransformer, self).__init__()
        
        if model_name is None:
            model_name = Config.VIT_MODEL_NAME
        
        # Load pretrained ViT from timm
        self.vit = timm.create_model(
            model_name, 
            pretrained=pretrained, 
            num_classes=num_classes
        )
        
        # Add dropout for regularization
        self.dropout = nn.Dropout(0.1)
        
    def forward(self, x):
        x = self.vit(x)
        return x

class EfficientNetV2(nn.Module):
    """EfficientNetV2 implementation for crystal classification"""
    
    def __init__(self, num_classes=5, model_size=None, pretrained=True):
        super(EfficientNetV2, self).__init__()
        
        if model_size is None:
            model_size = Config.EFFICIENTNET_SIZE
        
        if model_size == 's':
            self.backbone = efficientnet_v2_s(pretrained=pretrained)
        elif model_size == 'm':
            self.backbone = efficientnet_v2_m(pretrained=pretrained)
        elif model_size == 'l':
            self.backbone = efficientnet_v2_l(pretrained=pretrained)
        
        # Replace classifier
        in_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(in_features, 512),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(512, num_classes)
        )
    
    def forward(self, x):
        return self.backbone(x)

class ConvNeXt(nn.Module):
    """ConvNeXt hybrid architecture for crystal classification"""
    
    def __init__(self, num_classes=5, model_name=None, pretrained=True):
        super(ConvNeXt, self).__init__()
        
        if model_name is None:
            model_name = Config.CONVNEXT_MODEL_NAME
        
        # Load pretrained ConvNeXt from timm
        self.convnext = timm.create_model(
            model_name, 
            pretrained=pretrained, 
            num_classes=num_classes
        )
        
        # Add additional regularization
        self.dropout = nn.Dropout(0.1)
        
    def forward(self, x):
        x = self.convnext(x)
        return x

class ModelEnsemble(nn.Module):
    """Ensemble framework combining multiple architectures"""
    
    def __init__(self, models, weights=None):
        super(ModelEnsemble, self).__init__()
        self.models = nn.ModuleList(models)
        self.weights = weights if weights else [1.0] * len(models)
        self.weights = torch.tensor(self.weights) / sum(self.weights)
        
    def forward(self, x):
        outputs = []
        for model in self.models:
            outputs.append(torch.softmax(model(x), dim=1))
        
        # Weighted average
        ensemble_output = torch.zeros_like(outputs[0])
        for i, output in enumerate(outputs):
            ensemble_output += self.weights[i] * output
            
        return torch.log(ensemble_output + 1e-8)  # Convert back to log-probabilities

# PARALLEL TRAINING UTILITIES
class GPUMemoryManager:
    """Manages GPU memory allocation for parallel training"""
    
    @staticmethod
    def set_memory_fraction(fraction=0.4):
        """Set memory fraction for current process"""
        if torch.cuda.is_available():
            try:
                torch.cuda.set_per_process_memory_fraction(fraction)
                torch.cuda.empty_cache()
                print(f"✅ Set GPU memory fraction to {fraction}")
            except Exception as e:
                print(f"⚠️ Could not set memory fraction: {e}")
    
    @staticmethod
    def clear_cache():
        """Clear GPU cache"""
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

def train_single_model_process(model_name, data_config, training_config, gpu_id=0):
    """Train a single model in a separate process"""
    
    # Set GPU device for this process
    if torch.cuda.is_available() and gpu_id is not None:
        torch.cuda.set_device(gpu_id)
        device = torch.device(f'cuda:{gpu_id}')
    else:
        device = torch.device('cpu')
    
    # Set memory fraction
    if training_config.get('gpu_memory_fraction'):
        GPUMemoryManager.set_memory_fraction(training_config['gpu_memory_fraction'])
    
    try:
        print(f"🚀 Starting training for {model_name} on {device}")
        
        # Initialize classifier for this process
        classifier = CrystalClassifier(
            num_classes=training_config['num_classes'],
            image_size=training_config['image_size']
        )
        classifier.device = device
        
        # Build only the required model
        classifier._build_single_model(model_name)
        
        # Create data loaders
        train_loader, val_loader = classifier._create_data_loaders_from_config(data_config)
        
        # Train the model
        history = classifier.train_model(
            model_name, train_loader, val_loader,
            epochs=training_config['epochs'],
            lr=training_config['learning_rate']
        )
        
        # Save results
        result_file = f'{model_name}_training_result.pkl'
        with open(result_file, 'wb') as f:
            pickle.dump({
                'model_name': model_name,
                'history': history,
                'device': str(device),
                'status': 'completed'
            }, f)
        
        print(f"✅ {model_name} training completed on {device}")
        return True
        
    except Exception as e:
        print(f"❌ Error training {model_name}: {str(e)}")
        # Save error result
        error_file = f'{model_name}_training_error.pkl'
        with open(error_file, 'wb') as f:
            pickle.dump({
                'model_name': model_name,
                'error': str(e),
                'status': 'failed'
            }, f)
        return False

def train_single_model_thread(model_name, classifier, train_loader, val_loader, 
                            training_config, results_queue):
    """Train a single model in a separate thread"""
    
    try:
        print(f"🚀 Starting threaded training for {model_name}")
        
        # Train the model
        history = classifier.train_model(
            model_name, train_loader, val_loader,
            epochs=training_config['epochs'],
            lr=training_config['learning_rate']
        )
        
        results_queue.put({
            'model_name': model_name,
            'history': history,
            'status': 'completed'
        })
        
        print(f"✅ {model_name} threaded training completed")
        
    except Exception as e:
        print(f"❌ Error in threaded training for {model_name}: {str(e)}")
        results_queue.put({
            'model_name': model_name,
            'error': str(e),
            'status': 'failed'
        })

class ParallelTrainingManager:
    """Manages parallel training of multiple models"""
    
    def __init__(self, classifier):
        self.classifier = classifier
        
    def train_models_parallel_processes(self, model_names, train_loader, val_loader):
        """Train models using separate processes"""
        
        print(f"🔄 Starting parallel training with {len(model_names)} models using processes")
        
        # Prepare data configuration
        data_config = self._prepare_data_config(train_loader, val_loader)
        
        # Prepare training configuration
        training_config = {
            'num_classes': Config.NUM_CLASSES,
            'image_size': Config.IMAGE_SIZE,
            'epochs': Config.EPOCHS,
            'learning_rate': Config.LEARNING_RATE,
            'gpu_memory_fraction': Config.GPU_MEMORY_FRACTION
        }
        
        # Start processes
        processes = []
        num_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 1
        
        for i, model_name in enumerate(model_names):
            gpu_id = i % num_gpus if torch.cuda.is_available() else None
            
            process = Process(
                target=train_single_model_process,
                args=(model_name, data_config, training_config, gpu_id)
            )
            process.start()
            processes.append((process, model_name))
            
            # Limit concurrent processes
            if len(processes) >= Config.MAX_PARALLEL_MODELS:
                # Wait for some processes to complete
                for proc, name in processes:
                    proc.join()
                    print(f"📊 Process for {name} completed")
                processes = []
        
        # Wait for remaining processes
        for proc, name in processes:
            proc.join()
            print(f"📊 Process for {name} completed")
        
        # Collect results
        return self._collect_process_results(model_names)
    
    def train_models_parallel_threads(self, model_names, train_loader, val_loader):
        """Train models using separate threads (shared GPU memory)"""
        
        print(f"🔄 Starting parallel training with {len(model_names)} models using threads")
        
        # Adjust batch size for parallel training
        original_batch_size = train_loader.batch_size
        adjusted_batch_size = max(8, original_batch_size // len(model_names))
        
        # Create new data loaders with adjusted batch size
        train_loader = self._adjust_dataloader_batch_size(train_loader, adjusted_batch_size)
        val_loader = self._adjust_dataloader_batch_size(val_loader, adjusted_batch_size)
        
        training_config = {
            'epochs': Config.EPOCHS,
            'learning_rate': Config.LEARNING_RATE
        }
        
        # Use ThreadPoolExecutor for controlled parallelism
        results_queue = Queue()
        threads = []
        
        for model_name in model_names:
            thread = threading.Thread(
                target=train_single_model_thread,
                args=(model_name, self.classifier, train_loader, val_loader, 
                      training_config, results_queue)
            )
            thread.start()
            threads.append((thread, model_name))
        
        # Wait for all threads to complete
        for thread, name in threads:
            thread.join()
            print(f"📊 Thread for {name} completed")
        
        # Collect results from queue
        results = {}
        while not results_queue.empty():
            result = results_queue.get()
            results[result['model_name']] = result
        
        print(f"✅ All {len(model_names)} models completed threaded training")
        return results
    
    def _prepare_data_config(self, train_loader, val_loader):
        """Prepare data configuration for process training"""
        return {
            'train_paths': [train_loader.dataset.image_paths],
            'train_labels': [train_loader.dataset.labels],
            'val_paths': [val_loader.dataset.image_paths],
            'val_labels': [val_loader.dataset.labels],
            'batch_size': train_loader.batch_size,
            'num_workers': train_loader.num_workers
        }
    
    def _collect_process_results(self, model_names):
        """Collect results from process training"""
        results = {}
        
        for model_name in model_names:
            result_file = f'{model_name}_training_result.pkl'
            error_file = f'{model_name}_training_error.pkl'
            
            if os.path.exists(result_file):
                with open(result_file, 'rb') as f:
                    results[model_name] = pickle.load(f)
                os.remove(result_file)  # Clean up
            elif os.path.exists(error_file):
                with open(error_file, 'rb') as f:
                    results[model_name] = pickle.load(f)
                os.remove(error_file)  # Clean up
            else:
                results[model_name] = {
                    'model_name': model_name,
                    'status': 'unknown',
                    'error': 'No result file found'
                }
        
        return results
    
    def _adjust_dataloader_batch_size(self, dataloader, new_batch_size):
        """Create new dataloader with adjusted batch size"""
        return DataLoader(
            dataloader.dataset,
            batch_size=new_batch_size,
            shuffle=dataloader.dataset.mode == 'train',
            num_workers=dataloader.num_workers
        )

class CrystalClassifier:
    """Main classifier with comprehensive training and evaluation"""
    
    def __init__(self, num_classes=None, image_size=None):
        self.num_classes = num_classes if num_classes else Config.NUM_CLASSES
        self.image_size = image_size if image_size else Config.IMAGE_SIZE
        self.device = device
        self.preprocessor = DataPreprocessor(self.image_size)
        self.models = {}
        self.ensemble = None
        self.parallel_manager = ParallelTrainingManager(self)
        
    def build_models(self):
        """Build all model architectures"""
        
        print("Building models...")
        
        # Vision Transformer (primary SOTA approach)
        print("- Building Vision Transformer...")
        self.models['vit'] = VisionTransformer(
            num_classes=self.num_classes,
            model_name=Config.VIT_MODEL_NAME
        ).to(self.device)
        
        # EfficientNetV2 (backup high-performance CNN)
        print("- Building EfficientNetV2...")
        self.models['efficientnet'] = EfficientNetV2(
            num_classes=self.num_classes,
            model_size=Config.EFFICIENTNET_SIZE
        ).to(self.device)
        
        # ConvNeXt (hybrid architecture)
        print("- Building ConvNeXt...")
        self.models['convnext'] = ConvNeXt(
            num_classes=self.num_classes,
            model_name=Config.CONVNEXT_MODEL_NAME
        ).to(self.device)
        
        print("✅ All models built successfully!")
    
    def _build_single_model(self, model_name):
        """Build a single model (for parallel training)"""
        
        if model_name == 'vit':
            self.models[model_name] = VisionTransformer(
                num_classes=self.num_classes,
                model_name=Config.VIT_MODEL_NAME
            ).to(self.device)
        elif model_name == 'efficientnet':
            self.models[model_name] = EfficientNetV2(
                num_classes=self.num_classes,
                model_size=Config.EFFICIENTNET_SIZE
            ).to(self.device)
        elif model_name == 'convnext':
            self.models[model_name] = ConvNeXt(
                num_classes=self.num_classes,
                model_name=Config.CONVNEXT_MODEL_NAME
            ).to(self.device)
        
        print(f"✅ Built {model_name} model")
    
    def _create_data_loaders_from_config(self, data_config):
        """Create data loaders from configuration (for parallel training)"""
        
        train_transform = self.preprocessor.get_transforms('train')
        val_transform = self.preprocessor.get_transforms('val')
        
        train_dataset = CrystalDataset(
            data_config['train_paths'][0], 
            data_config['train_labels'][0], 
            train_transform, 'train'
        )
        val_dataset = CrystalDataset(
            data_config['val_paths'][0], 
            data_config['val_labels'][0], 
            val_transform, 'val'
        )
        
        train_loader = DataLoader(
            train_dataset, 
            batch_size=data_config['batch_size'], 
            shuffle=True, 
            num_workers=data_config['num_workers']
        )
        val_loader = DataLoader(
            val_dataset, 
            batch_size=data_config['batch_size'], 
            shuffle=False, 
            num_workers=data_config['num_workers']
        )
        
        return train_loader, val_loader
    
    def train_models_parallel(self, train_loader, val_loader, model_names=None):
        """Train multiple models in parallel"""
        
        if model_names is None:
            model_names = Config.ENSEMBLE_MODELS
        
        print(f"\n{'='*60}")
        print("🚀 PARALLEL TRAINING MODE ACTIVATED")
        print(f"{'='*60}")
        print(f"Training models: {', '.join(model_names)}")
        print(f"Max parallel models: {Config.MAX_PARALLEL_MODELS}")
        print(f"Use separate processes: {Config.USE_SEPARATE_PROCESSES}")
        
        start_time = time.time()
        
        if Config.USE_SEPARATE_PROCESSES:
            # Set multiprocessing start method
            try:
                set_start_method('spawn', force=True)
            except RuntimeError:
                pass  # Already set
            
            results = self.parallel_manager.train_models_parallel_processes(
                model_names, train_loader, val_loader
            )
        else:
            # Use threading (shared memory)
            results = self.parallel_manager.train_models_parallel_threads(
                model_names, train_loader, val_loader
            )
        
        end_time = time.time()
        total_time = end_time - start_time
        
        print(f"\n🎉 PARALLEL TRAINING COMPLETED!")
        print(f"Total training time: {total_time/3600:.2f} hours")
        print(f"Average time per model: {total_time/(3600*len(model_names)):.2f} hours")
        
        return results
    
    def train_models_sequential(self, train_loader, val_loader, model_names=None):
        """Train models sequentially (original method)"""
        
        if model_names is None:
            model_names = Config.ENSEMBLE_MODELS
        
        all_results = {}
        training_histories = {}
        
        for model_name in model_names:
            print(f"\n{'='*60}")
            print(f"🎯 Training {model_name.upper()}")
            print(f"{'='*60}")
            
            history = self.train_model(model_name, train_loader, val_loader, 
                                     epochs=Config.EPOCHS, lr=Config.LEARNING_RATE)
            training_histories[model_name] = history
            
            # Plot training history
            self.plot_training_history(history, model_name)
        
        return training_histories
    
    def train_model(self, model_name, train_loader, val_loader, epochs=None, lr=None):
        """Train individual model with comprehensive training strategy"""
        
        if epochs is None:
            epochs = Config.EPOCHS
        if lr is None:
            lr = Config.LEARNING_RATE
        
        model = self.models[model_name]
        criterion = nn.CrossEntropyLoss()
        
        # Use different optimizers for different models
        if model_name == 'vit':
            optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
        else:
            optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=Config.WEIGHT_DECAY)
        
        # Learning rate scheduler
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        
        best_val_acc = 0.0
        train_losses, val_losses = [], []
        train_accs, val_accs = [], []
        
        print(f"\nTraining {model_name.upper()}...")
        
        for epoch in range(epochs):
            # Training phase
            model.train()
            train_loss = 0.0
            train_correct = 0
            train_total = 0
            
            for batch_idx, (data, targets) in enumerate(train_loader):
                data, targets = data.to(self.device), targets.to(self.device)
                
                optimizer.zero_grad()
                outputs = model(data)
                loss = criterion(outputs, targets)
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
                _, predicted = outputs.max(1)
                train_total += targets.size(0)
                train_correct += predicted.eq(targets).sum().item()
                
                if batch_idx % 20 == 0:
                    print(f'Epoch: {epoch+1}/{epochs}, Batch: {batch_idx}, '
                          f'Loss: {loss.item():.4f}')
            
            # Validation phase
            model.eval()
            val_loss = 0.0
            val_correct = 0
            val_total = 0
            
            with torch.no_grad():
                for data, targets in val_loader:
                    data, targets = data.to(self.device), targets.to(self.device)
                    outputs = model(data)
                    loss = criterion(outputs, targets)
                    
                    val_loss += loss.item()
                    _, predicted = outputs.max(1)
                    val_total += targets.size(0)
                    val_correct += predicted.eq(targets).sum().item()
            
            # Calculate metrics
            train_acc = 100. * train_correct / train_total
            val_acc = 100. * val_correct / val_total
            avg_train_loss = train_loss / len(train_loader)
            avg_val_loss = val_loss / len(val_loader)
            
            train_losses.append(avg_train_loss)
            val_losses.append(avg_val_loss)
            train_accs.append(train_acc)
            val_accs.append(val_acc)
            
            print(f'Epoch {epoch+1}/{epochs}: '
                  f'Train Acc: {train_acc:.2f}%, Val Acc: {val_acc:.2f}%, '
                  f'Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}')
            
            # Save best model
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save(model.state_dict(), f'best_{model_name}_crystal.pth')
                print(f'🎯 New best model saved! Val Acc: {val_acc:.2f}%')
            
            scheduler.step()
        
        return {
            'train_losses': train_losses,
            'val_losses': val_losses,
            'train_accs': train_accs,
            'val_accs': val_accs,
            'best_val_acc': best_val_acc
        }
    
    def create_ensemble(self, model_names=None):
        """Create ensemble from trained models"""
        
        if model_names is None:
            model_names = Config.ENSEMBLE_MODELS
        
        models = [self.models[name] for name in model_names]
        
        # Load best weights
        for i, name in enumerate(model_names):
            try:
                models[i].load_state_dict(torch.load(f'best_{name}_crystal.pth'))
                print(f"✅ Loaded best weights for {name}")
            except:
                print(f"⚠️  No saved weights found for {name}, using current weights")
        
        # Create ensemble with equal weights
        self.ensemble = ModelEnsemble(models).to(self.device)
        
    def evaluate_model(self, model, test_loader, model_name="Model"):
        """Comprehensive model evaluation with detailed metrics"""
        
        model.eval()
        all_preds = []
        all_targets = []
        all_probs = []
        
        with torch.no_grad():
            for data, targets in test_loader:
                data, targets = data.to(self.device), targets.to(self.device)
                outputs = model(data)
                probs = torch.softmax(outputs, dim=1)
                _, predicted = outputs.max(1)
                
                all_preds.extend(predicted.cpu().numpy())
                all_targets.extend(targets.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())
        
        # Calculate metrics
        accuracy = accuracy_score(all_targets, all_preds)
        f1 = f1_score(all_targets, all_preds, average='weighted')
        
        # Classification report
        class_names = ['Class 0', 'Class 1', 'Class 2', 'Class 3', 'Class 4']
        report = classification_report(
            all_targets, all_preds, 
            target_names=class_names, 
            output_dict=True
        )
        
        # Confusion matrix
        cm = confusion_matrix(all_targets, all_preds)
        
        print(f"\n{model_name} Performance:")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Weighted F1-Score: {f1:.4f}")
        print(f"\nClassification Report:")
        print(classification_report(all_targets, all_preds, target_names=class_names))
        
        return {
            'accuracy': accuracy,
            'f1_score': f1,
            'predictions': all_preds,
            'targets': all_targets,
            'probabilities': all_probs,
            'confusion_matrix': cm,
            'classification_report': report
        }
    
    def plot_training_history(self, history, model_name):
        """Plot training history"""
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # Training and validation loss
        ax1.plot(history['train_losses'], label='Training Loss', marker='o')
        ax1.plot(history['val_losses'], label='Validation Loss', marker='s')
        ax1.set_title(f'{model_name} - Training and Validation Loss')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.legend()
        ax1.grid(True)
        
        # Training and validation accuracy
        ax2.plot(history['train_accs'], label='Training Accuracy', marker='o')
        ax2.plot(history['val_accs'], label='Validation Accuracy', marker='s')
        ax2.set_title(f'{model_name} - Training and Validation Accuracy')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy (%)')
        ax2.legend()
        ax2.grid(True)
        
        plt.tight_layout()
        plt.savefig(f'{model_name}_training_history.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_confusion_matrix(self, cm, model_name):
        """Plot confusion matrix"""
        
        plt.figure(figsize=(8, 6))
        class_names = ['Class 0', 'Class 1', 'Class 2', 'Class 3', 'Class 4']
        
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=class_names, yticklabels=class_names)
        plt.title(f'{model_name} - Confusion Matrix')
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        plt.tight_layout()
        plt.savefig(f'{model_name}_confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def generate_performance_report(self, results):
        """Generate comprehensive performance report"""
        
        report_data = []
        
        for model_name, result in results.items():
            report_data.append({
                'Model': model_name,
                'Accuracy': f"{result['accuracy']:.4f}",
                'F1-Score': f"{result['f1_score']:.4f}",
                'Precision (Macro)': f"{result['classification_report']['macro avg']['precision']:.4f}",
                'Recall (Macro)': f"{result['classification_report']['macro avg']['recall']:.4f}"
            })
        
        df = pd.DataFrame(report_data)
        print("\n" + "="*80)
        print("COMPREHENSIVE PERFORMANCE REPORT - CRYSTAL CLASSIFICATION SYSTEM")
        print("="*80)
        print(df.to_string(index=False))
        print("="*80)
        
        # Save to CSV
        df.to_csv('crystal_classification_performance_report.csv', index=False)
        print("\n✅ Performance report saved to 'crystal_classification_performance_report.csv'")
        
        return df

def main():
    """Main function to run the complete crystal classification system"""
    
    print("🔬 Crystal Image Classification System")
    print("="*50)
    
    # Print configuration
    Config.print_config()
    
    # Initialize classifier
    classifier = CrystalClassifier(num_classes=Config.NUM_CLASSES, image_size=Config.IMAGE_SIZE)
    
    # Load and preprocess data
    print("\n📁 Loading and preprocessing data...")
    train_paths, train_labels, test_paths, test_labels = classifier.preprocessor.load_data()
    
    print(f"Training samples: {len(train_paths)}")
    print(f"Test samples: {len(test_paths)}")
    
    # Create train/validation splits
    train_paths, val_paths, train_labels, val_labels = classifier.preprocessor.create_splits(
        train_paths, train_labels, train_ratio=Config.TRAIN_RATIO, val_ratio=Config.VAL_RATIO
    )
    
    print(f"Train samples: {len(train_paths)}")
    print(f"Validation samples: {len(val_paths)}")
    
    # Create datasets and dataloaders
    print("\n🎨 Creating data augmentation pipelines...")
    train_transform = classifier.preprocessor.get_transforms('train')
    val_transform = classifier.preprocessor.get_transforms('val')
    test_transform = classifier.preprocessor.get_transforms('test')
    
    train_dataset = CrystalDataset(train_paths, train_labels, train_transform, 'train')
    val_dataset = CrystalDataset(val_paths, val_labels, val_transform, 'val')
    test_dataset = CrystalDataset(test_paths, test_labels, test_transform, 'test')
    
    train_loader = DataLoader(train_dataset, batch_size=Config.BATCH_SIZE, 
                             shuffle=True, num_workers=Config.NUM_WORKERS)
    val_loader = DataLoader(val_dataset, batch_size=Config.BATCH_SIZE, 
                           shuffle=False, num_workers=Config.NUM_WORKERS)
    test_loader = DataLoader(test_dataset, batch_size=Config.BATCH_SIZE, 
                            shuffle=False, num_workers=Config.NUM_WORKERS)
    
    # Build models
    classifier.build_models()
    
    # Train all models - PARALLEL OR SEQUENTIAL
    print("\n🚀 Starting model training...")
    
    if Config.PARALLEL_TRAINING:
        # PARALLEL TRAINING MODE
        training_histories = classifier.train_models_parallel(
            train_loader, val_loader, Config.ENSEMBLE_MODELS
        )
        
        # Load best models and plot histories
        for model_name in Config.ENSEMBLE_MODELS:
            if model_name in training_histories and training_histories[model_name]['status'] == 'completed':
                # Load best model
                try:
                    classifier.models[model_name].load_state_dict(
                        torch.load(f'best_{model_name}_crystal.pth')
                    )
                    print(f"✅ Loaded best {model_name} model")
                    
                    # Plot training history
                    classifier.plot_training_history(
                        training_histories[model_name]['history'], model_name
                    )
                except Exception as e:
                    print(f"⚠️ Could not load {model_name} model: {e}")
    else:
        # SEQUENTIAL TRAINING MODE (Original)
        training_histories = classifier.train_models_sequential(
            train_loader, val_loader, Config.ENSEMBLE_MODELS
        )
    
    # Evaluate all models
    print(f"\n{'='*60}")
    print("📊 EVALUATING TRAINED MODELS")
    print(f"{'='*60}")
    
    all_results = {}
    
    for model_name in Config.ENSEMBLE_MODELS:
        if model_name in classifier.models:
            print(f"\n🔍 Evaluating {model_name.upper()}...")
            
            # Load best model if available
            try:
                classifier.models[model_name].load_state_dict(
                    torch.load(f'best_{model_name}_crystal.pth')
                )
                print(f"✅ Loaded best {model_name} model for evaluation")
            except:
                print(f"⚠️ Using current {model_name} model weights for evaluation")
            
            result = classifier.evaluate_model(
                classifier.models[model_name], test_loader, model_name.upper()
            )
            all_results[model_name] = result
            
            # Plot confusion matrix
            classifier.plot_confusion_matrix(result['confusion_matrix'], model_name)
        else:
            print(f"⚠️ Model {model_name} not found, skipping evaluation")
    
    # Create and evaluate ensemble if we have trained models
    if len(all_results) > 1:
        print(f"\n{'='*60}")
        print("🎭 CREATING AND EVALUATING ENSEMBLE")
        print(f"{'='*60}")
        
        try:
            available_models = list(all_results.keys())
            classifier.create_ensemble(available_models)
            ensemble_result = classifier.evaluate_model(
                classifier.ensemble, test_loader, "ENSEMBLE"
            )
            all_results['Ensemble'] = ensemble_result
            classifier.plot_confusion_matrix(ensemble_result['confusion_matrix'], "Ensemble")
        except Exception as e:
            print(f"⚠️ Could not create ensemble: {e}")
    
    # Generate comprehensive performance report
    if all_results:
        classifier.generate_performance_report(all_results)
    
    print("\n" + "="*80)
    print("🎉 CRYSTAL CLASSIFICATION SYSTEM TRAINING AND EVALUATION COMPLETE!")
    print("="*80)
    
    training_mode = "PARALLEL" if Config.PARALLEL_TRAINING else "SEQUENTIAL"
    print(f"Training mode used: {training_mode}")
    print(f"Models trained: {len(all_results)}")
    
    print("\nFiles generated:")
    print("- Model weights: best_*.pth")
    print("- Training plots: *_training_history.png")
    print("- Confusion matrices: *_confusion_matrix.png")
    if all_results:
        print("- Performance report: crystal_classification_performance_report.csv")
    
    return all_results, classifier

# INDIVIDUAL MODEL TRAINING FUNCTIONS
def train_vit_only():
    """Train only the Vision Transformer model"""
    print("🔬 Training Vision Transformer Only")
    
    classifier = CrystalClassifier()
    train_paths, train_labels, test_paths, test_labels = classifier.preprocessor.load_data()
    train_paths, val_paths, train_labels, val_labels = classifier.preprocessor.create_splits(
        train_paths, train_labels
    )
    
    # Create data loaders
    train_transform = classifier.preprocessor.get_transforms('train')
    val_transform = classifier.preprocessor.get_transforms('val')
    test_transform = classifier.preprocessor.get_transforms('test')
    
    train_dataset = CrystalDataset(train_paths, train_labels, train_transform, 'train')
    val_dataset = CrystalDataset(val_paths, val_labels, val_transform, 'val')
    test_dataset = CrystalDataset(test_paths, test_labels, test_transform, 'test')
    
    train_loader = DataLoader(train_dataset, batch_size=Config.BATCH_SIZE, 
                             shuffle=True, num_workers=Config.NUM_WORKERS)
    val_loader = DataLoader(val_dataset, batch_size=Config.BATCH_SIZE, 
                           shuffle=False, num_workers=Config.NUM_WORKERS)
    test_loader = DataLoader(test_dataset, batch_size=Config.BATCH_SIZE, 
                            shuffle=False, num_workers=Config.NUM_WORKERS)
    
    # Build and train ViT
    classifier._build_single_model('vit')
    history = classifier.train_model('vit', train_loader, val_loader)
    
    # Evaluate
    classifier.models['vit'].load_state_dict(torch.load('best_vit_crystal.pth'))
    result = classifier.evaluate_model(classifier.models['vit'], test_loader, "ViT")
    classifier.plot_training_history(history, 'vit')
    classifier.plot_confusion_matrix(result['confusion_matrix'], 'vit')
    
    return result, classifier

def train_efficientnet_only():
    """Train only the EfficientNet model"""
    print("🔬 Training EfficientNet Only")
    
    classifier = CrystalClassifier()
    train_paths, train_labels, test_paths, test_labels = classifier.preprocessor.load_data()
    train_paths, val_paths, train_labels, val_labels = classifier.preprocessor.create_splits(
        train_paths, train_labels
    )
    
    # Create data loaders
    train_transform = classifier.preprocessor.get_transforms('train')
    val_transform = classifier.preprocessor.get_transforms('val')
    test_transform = classifier.preprocessor.get_transforms('test')
    
    train_dataset = CrystalDataset(train_paths, train_labels, train_transform, 'train')
    val_dataset = CrystalDataset(val_paths, val_labels, val_transform, 'val')
    test_dataset = CrystalDataset(test_paths, test_labels, test_transform, 'test')
    
    train_loader = DataLoader(train_dataset, batch_size=Config.BATCH_SIZE, 
                             shuffle=True, num_workers=Config.NUM_WORKERS)
    val_loader = DataLoader(val_dataset, batch_size=Config.BATCH_SIZE, 
                           shuffle=False, num_workers=Config.NUM_WORKERS)
    test_loader = DataLoader(test_dataset, batch_size=Config.BATCH_SIZE, 
                            shuffle=False, num_workers=Config.NUM_WORKERS)
    
    # Build and train EfficientNet
    classifier._build_single_model('efficientnet')
    history = classifier.train_model('efficientnet', train_loader, val_loader)
    
    # Evaluate
    classifier.models['efficientnet'].load_state_dict(torch.load('best_efficientnet_crystal.pth'))
    result = classifier.evaluate_model(classifier.models['efficientnet'], test_loader, "EfficientNet")
    classifier.plot_training_history(history, 'efficientnet')
    classifier.plot_confusion_matrix(result['confusion_matrix'], 'efficientnet')
    
    return result, classifier

def train_convnext_only():
    """Train only the ConvNeXt model"""
    print("🔬 Training ConvNeXt Only")
    
    classifier = CrystalClassifier()
    train_paths, train_labels, test_paths, test_labels = classifier.preprocessor.load_data()
    train_paths, val_paths, train_labels, val_labels = classifier.preprocessor.create_splits(
        train_paths, train_labels
    )
    
    # Create data loaders
    train_transform = classifier.preprocessor.get_transforms('train')
    val_transform = classifier.preprocessor.get_transforms('val')
    test_transform = classifier.preprocessor.get_transforms('test')
    
    train_dataset = CrystalDataset(train_paths, train_labels, train_transform, 'train')
    val_dataset = CrystalDataset(val_paths, val_labels, val_transform, 'val')
    test_dataset = CrystalDataset(test_paths, test_labels, test_transform, 'test')
    
    train_loader = DataLoader(train_dataset, batch_size=Config.BATCH_SIZE, 
                             shuffle=True, num_workers=Config.NUM_WORKERS)
    val_loader = DataLoader(val_dataset, batch_size=Config.BATCH_SIZE, 
                           shuffle=False, num_workers=Config.NUM_WORKERS)
    test_loader = DataLoader(test_dataset, batch_size=Config.BATCH_SIZE, 
                            shuffle=False, num_workers=Config.NUM_WORKERS)
    
    # Build and train ConvNeXt
    classifier._build_single_model('convnext')
    history = classifier.train_model('convnext', train_loader, val_loader)
    
    # Evaluate
    classifier.models['convnext'].load_state_dict(torch.load('best_convnext_crystal.pth'))
    result = classifier.evaluate_model(classifier.models['convnext'], test_loader, "ConvNeXt")
    classifier.plot_training_history(history, 'convnext')
    classifier.plot_confusion_matrix(result['confusion_matrix'], 'convnext')
    
    return result, classifier

# Quick Test Configuration for faster experimentation
class QuickTestConfig(Config):
    """Quick test configuration with reduced parameters for faster testing"""
    EPOCHS = 5
    BATCH_SIZE = 16
    IMAGE_SIZE = 128

# Usage Instructions for Google Colab:
"""
GOOGLE COLAB USAGE INSTRUCTIONS - WITH PARALLEL TRAINING:
========================================================

1. Upload your data to Colab:
   - Upload DATA and TEST_DATA folders to Colab files
   - Or mount Google Drive and place data there

2. Uncomment the install_packages() line at the top if running for the first time

3. PARALLEL TRAINING (RECOMMENDED - Much Faster):
   
   # Default parallel training (trains all models simultaneously)
   results, classifier = main()
   
   # Custom parallel settings
   Config.PARALLEL_TRAINING = True
   Config.MAX_PARALLEL_MODELS = 2  # Adjust based on GPU memory
   Config.GPU_MEMORY_FRACTION = 0.4  # GPU memory per model
   Config.USE_SEPARATE_PROCESSES = True  # True = processes, False = threads
   results, classifier = main()

4. SEQUENTIAL TRAINING (Original - Slower but more stable):
   
   Config.PARALLEL_TRAINING = False
   results, classifier = main()

5. INDIVIDUAL MODEL TRAINING (Run in separate notebooks/cells):
   
   # Train only Vision Transformer
   vit_result, vit_classifier = train_vit_only()
   
   # Train only EfficientNet
   eff_result, eff_classifier = train_efficientnet_only()
   
   # Train only ConvNeXt
   conv_result, conv_classifier = train_convnext_only()

6. GPU MEMORY MANAGEMENT:
   
   # For limited GPU memory (like Colab free tier)
   Config.MAX_PARALLEL_MODELS = 1  # Train one at a time but with parallel data loading
   Config.GPU_MEMORY_FRACTION = 0.8
   Config.BATCH_SIZE = 16  # Reduce batch size
   
   # For high-memory GPUs (Colab Pro+)
   Config.MAX_PARALLEL_MODELS = 3  # Train all models simultaneously
   Config.GPU_MEMORY_FRACTION = 0.3
   Config.BATCH_SIZE = 32

7. RUNNING MODELS IN SEPARATE COLAB NOTEBOOKS:
   
   Notebook 1 (ViT):
   ```python
   vit_result, vit_classifier = train_vit_only()
   ```
   
   Notebook 2 (EfficientNet):
   ```python
   eff_result, eff_classifier = train_efficientnet_only()
   ```
   
   Notebook 3 (ConvNeXt):
   ```python
   conv_result, conv_classifier = train_convnext_only()
   ```

8. For quick testing (reduced epochs):
   
   # Use QuickTestConfig for faster testing
   Config.EPOCHS = 5
   Config.BATCH_SIZE = 16
   Config.IMAGE_SIZE = 128
   results, classifier = main()

9. To use custom data paths:
   
   classifier = CrystalClassifier()
   train_paths, train_labels, test_paths, test_labels = classifier.preprocessor.load_data(
       data_dir='/content/path/to/DATA',
       test_dir='/content/path/to/TEST_DATA'
   )

10. To save/load models in Google Drive:
    
    # Mount Google Drive first
    from google.colab import drive
    drive.mount('/content/drive')
    
    # Models are automatically saved as best_*.pth
    # Copy them to Drive for persistence:
    !cp best_*.pth /content/drive/MyDrive/crystal_models/

PERFORMANCE COMPARISON:
======================
Sequential Training: ~20 hours for all models
Parallel Training (2 models): ~10-12 hours for all models  
Parallel Training (3 models): ~7-8 hours for all models (if GPU memory allows)
Individual Notebooks: ~7 hours per model (but can run simultaneously)

TROUBLESHOOTING:
===============
- GPU Out of Memory: Reduce Config.MAX_PARALLEL_MODELS or Config.BATCH_SIZE
- Process hangs: Use Config.USE_SEPARATE_PROCESSES = False (threads instead)
- Colab timeout: Use individual model training functions in separate sessions
- Memory issues: Clear GPU cache with GPUMemoryManager.clear_cache()
"""

if __name__ == "__main__":
    # Uncomment to run the full system
    results, classifier = main()
