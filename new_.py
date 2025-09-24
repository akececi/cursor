"""
Crystal Image Classification System
State-of-the-art image classification for microscopic crystal images
Supports Vision Transformer, EfficientNetV2, and ConvNeXt architectures with ensemble methods
"""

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

# Set device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

class CrystalDataset(Dataset):
    """Custom dataset for crystal images with comprehensive preprocessing"""
    
    def __init__(self, image_paths, labels, transform=None, mode='train'):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform
        self.mode = mode
        
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        image_path = self.image_paths[idx]
        label = self.labels[idx]
        
        # Load image
        image = cv2.imread(image_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Apply histogram equalization for contrast enhancement
        if self.mode == 'train':
            image = self.histogram_equalization(image)
            image = self.noise_reduction(image)
        
        if self.transform:
            if isinstance(self.transform, A.Compose):
                image = self.transform(image=image)['image']
            else:
                image = Image.fromarray(image)
                image = self.transform(image)
        
        return image, label
    
    def histogram_equalization(self, image):
        """Apply histogram equalization for contrast enhancement"""
        # Convert to LAB color space
        lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
        # Apply CLAHE to L channel
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        lab[:,:,0] = clahe.apply(lab[:,:,0])
        # Convert back to RGB
        image = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        return image
    
    def noise_reduction(self, image):
        """Apply noise reduction filters for microscopy artifacts"""
        # Apply bilateral filter for noise reduction while preserving edges
        image = cv2.bilateralFilter(image, 9, 75, 75)
        return image

class DataPreprocessor:
    """Comprehensive data preprocessing and augmentation for crystal images"""
    
    def __init__(self, image_size=224):
        self.image_size = image_size
        self.class_mapping = {'01': 0, '3': 1, '4': 2, '7': 3, '8': 4}
        
    def get_transforms(self, mode='train'):
        """Get comprehensive augmentation strategies for crystal images"""
        
        if mode == 'train':
            return A.Compose([
                # Resize and crop
                A.Resize(256, 256),
                A.RandomCrop(self.image_size, self.image_size),
                
                # Crystal-specific augmentations
                A.Rotate(limit=360, p=0.8),  # Full rotation for crystals
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                
                # Brightness and contrast adjustments
                A.RandomBrightnessContrast(
                    brightness_limit=0.3, 
                    contrast_limit=0.3, 
                    p=0.7
                ),
                
                # Gaussian blur for focus variations
                A.GaussianBlur(blur_limit=(1, 3), p=0.3),
                
                # Advanced augmentations for microscopy
                A.GaussNoise(var_limit=(10.0, 50.0), p=0.3),
                A.ElasticTransform(p=0.2),
                A.OpticalDistortion(p=0.2),
                A.GridDistortion(p=0.2),
                
                # Color augmentations
                A.HueSaturationValue(
                    hue_shift_limit=20,
                    sat_shift_limit=30,
                    val_shift_limit=20,
                    p=0.5
                ),
                
                # Normalize
                A.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                ),
                ToTensorV2()
            ])
        
        else:  # validation/test
            return A.Compose([
                A.Resize(self.image_size, self.image_size),
                A.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                ),
                ToTensorV2()
            ])
    
    def load_data(self, data_dir='DATA', test_dir='TEST_DATA'):
        """Load and organize crystal image data"""
        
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
    
    def create_splits(self, paths, labels, train_ratio=0.7, val_ratio=0.15):
        """Create train/validation splits"""
        
        # First split: train + val vs test (but we already have test data)
        # So we split the training data into train and validation
        train_paths, val_paths, train_labels, val_labels = train_test_split(
            paths, labels, 
            test_size=val_ratio/(train_ratio + val_ratio),
            stratify=labels,
            random_state=42
        )
        
        return train_paths, val_paths, train_labels, val_labels

class VisionTransformer(nn.Module):
    """Vision Transformer implementation for crystal classification"""
    
    def __init__(self, num_classes=5, model_name='vit_base_patch16_224', pretrained=True):
        super(VisionTransformer, self).__init__()
        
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
    
    def __init__(self, num_classes=5, model_size='s', pretrained=True):
        super(EfficientNetV2, self).__init__()
        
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
    
    def __init__(self, num_classes=5, model_name='convnext_base', pretrained=True):
        super(ConvNeXt, self).__init__()
        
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

class CrystalClassifier:
    """Main classifier with comprehensive training and evaluation"""
    
    def __init__(self, num_classes=5, image_size=224):
        self.num_classes = num_classes
        self.image_size = image_size
        self.device = device
        self.preprocessor = DataPreprocessor(image_size)
        self.models = {}
        self.ensemble = None
        
    def build_models(self):
        """Build all model architectures"""
        
        # Vision Transformer (primary SOTA approach)
        self.models['vit'] = VisionTransformer(
            num_classes=self.num_classes,
            model_name='vit_base_patch16_224'
        ).to(self.device)
        
        # EfficientNetV2 (backup high-performance CNN)
        self.models['efficientnet'] = EfficientNetV2(
            num_classes=self.num_classes,
            model_size='s'
        ).to(self.device)
        
        # ConvNeXt (hybrid architecture)
        self.models['convnext'] = ConvNeXt(
            num_classes=self.num_classes,
            model_name='convnext_base'
        ).to(self.device)
        
        print("All models built successfully!")
        
    def train_model(self, model_name, train_loader, val_loader, epochs=50, lr=1e-4):
        """Train individual model with comprehensive training strategy"""
        
        model = self.models[model_name]
        criterion = nn.CrossEntropyLoss()
        
        # Use different optimizers for different models
        if model_name == 'vit':
            optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
        else:
            optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
        
        # Learning rate scheduler
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        
        best_val_acc = 0.0
        train_losses, val_losses = [], []
        train_accs, val_accs = [], []
        
        print(f"\nTraining {model_name}...")
        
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
                
                if batch_idx % 50 == 0:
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
                print(f'New best model saved! Val Acc: {val_acc:.2f}%')
            
            scheduler.step()
        
        return {
            'train_losses': train_losses,
            'val_losses': val_losses,
            'train_accs': train_accs,
            'val_accs': val_accs,
            'best_val_acc': best_val_acc
        }
    
    def create_ensemble(self, model_names=['vit', 'efficientnet', 'convnext']):
        """Create ensemble from trained models"""
        
        models = [self.models[name] for name in model_names]
        
        # Load best weights
        for i, name in enumerate(model_names):
            try:
                models[i].load_state_dict(torch.load(f'best_{name}_crystal.pth'))
                print(f"Loaded best weights for {name}")
            except:
                print(f"No saved weights found for {name}, using current weights")
        
        # Create ensemble with equal weights (can be optimized)
        self.ensemble = ModelEnsemble(models).to(self.device)
        
        # Save ensemble
        torch.save(self.ensemble.state_dict(), 'ensemble_best.pth')
        print("✅ Ensemble saved to ensemble_best.pth")
        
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
        
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
        
        # Training and validation loss
        ax1.plot(history['train_losses'], label='Training Loss')
        ax1.plot(history['val_losses'], label='Validation Loss')
        ax1.set_title(f'{model_name} - Training and Validation Loss')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.legend()
        ax1.grid(True)
        
        # Training and validation accuracy
        ax2.plot(history['train_accs'], label='Training Accuracy')
        ax2.plot(history['val_accs'], label='Validation Accuracy')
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
        print("\nPerformance report saved to 'crystal_classification_performance_report.csv'")
        
        return df

def main():
    """Main function to run the complete crystal classification system"""
    
    print("Crystal Image Classification System")
    print("="*50)
    
    # Initialize classifier
    classifier = CrystalClassifier(num_classes=5, image_size=224)
    
    # Load and preprocess data
    print("Loading and preprocessing data...")
    train_paths, train_labels, test_paths, test_labels = classifier.preprocessor.load_data()
    
    print(f"Training samples: {len(train_paths)}")
    print(f"Test samples: {len(test_paths)}")
    
    # Create train/validation splits
    train_paths, val_paths, train_labels, val_labels = classifier.preprocessor.create_splits(
        train_paths, train_labels, train_ratio=0.7, val_ratio=0.15
    )
    
    print(f"Train samples: {len(train_paths)}")
    print(f"Validation samples: {len(val_paths)}")
    
    # Create datasets and dataloaders
    train_transform = classifier.preprocessor.get_transforms('train')
    val_transform = classifier.preprocessor.get_transforms('val')
    test_transform = classifier.preprocessor.get_transforms('test')
    
    train_dataset = CrystalDataset(train_paths, train_labels, train_transform, 'train')
    val_dataset = CrystalDataset(val_paths, val_labels, val_transform, 'val')
    test_dataset = CrystalDataset(test_paths, test_labels, test_transform, 'test')
    
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=4)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=4)
    
    # Build models
    classifier.build_models()
    
    # Train all models
    all_results = {}
    training_histories = {}
    
    for model_name in ['vit', 'efficientnet', 'convnext']:
        print(f"\n{'='*60}")
        print(f"Training {model_name.upper()}")
        print(f"{'='*60}")
        
        history = classifier.train_model(model_name, train_loader, val_loader, epochs=30)
        training_histories[model_name] = history
        
        # Plot training history
        classifier.plot_training_history(history, model_name)
        
        # Load best model and evaluate
        classifier.models[model_name].load_state_dict(
            torch.load(f'best_{model_name}_crystal.pth')
        )
        
        result = classifier.evaluate_model(
            classifier.models[model_name], test_loader, model_name
        )
        all_results[model_name] = result
        
        # Plot confusion matrix
        classifier.plot_confusion_matrix(result['confusion_matrix'], model_name)
    
    # Create and evaluate ensemble
    print(f"\n{'='*60}")
    print("CREATING AND EVALUATING ENSEMBLE")
    print(f"{'='*60}")
    
    classifier.create_ensemble()
    ensemble_result = classifier.evaluate_model(
        classifier.ensemble, test_loader, "Ensemble"
    )
    all_results['Ensemble'] = ensemble_result
    classifier.plot_confusion_matrix(ensemble_result['confusion_matrix'], "Ensemble")
    
    # Generate comprehensive performance report
    classifier.generate_performance_report(all_results)
    
    print("\n" + "="*80)
    print("CRYSTAL CLASSIFICATION SYSTEM TRAINING AND EVALUATION COMPLETE!")
    print("="*80)
    print("\nFiles generated:")
    print("- Model weights: best_*.pth")
    print("- Training plots: *_training_history.png")
    print("- Confusion matrices: *_confusion_matrix.png")
    print("- Performance report: crystal_classification_performance_report.csv")

if __name__ == "__main__":
    main()
