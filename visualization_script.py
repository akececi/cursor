"""
Crystal Classification Model Performance Visualization Script
Comprehensive visualization tools for analyzing model performance with images
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
import cv2
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import random
from collections import defaultdict
import argparse
import json
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

class ModelPerformanceVisualizer:
    """Comprehensive visualization tool for crystal classification models"""
    
    def __init__(self, models_dict, test_loader, class_names=None, device='cuda'):
        """
        Initialize the visualizer
        
        Args:
            models_dict: Dictionary of trained models {'model_name': model}
            test_loader: DataLoader for test data
            class_names: List of class names (optional)
            device: Device to run models on
        """
        self.models = models_dict
        self.test_loader = test_loader
        self.device = device
        self.class_names = class_names if class_names else [f'Class {i}' for i in range(5)]
        self.colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FECA57']
        
        # Store predictions for each model
        self.predictions = {}
        self.probabilities = {}
        self.targets = []
        
        # Evaluation metrics
        self.metrics = {}
        
    def evaluate_all_models(self):
        """Evaluate all models and store predictions"""
        print("🔍 Evaluating all models...")
        
        # Get ground truth labels first
        if not self.targets:
            self._get_ground_truth()
        
        for model_name, model in self.models.items():
            print(f"Evaluating {model_name}...")
            preds, probs = self._evaluate_model(model)
            self.predictions[model_name] = preds
            self.probabilities[model_name] = probs
            
            # Calculate metrics
            accuracy = accuracy_score(self.targets, preds)
            f1 = f1_score(self.targets, preds, average='weighted')
            
            self.metrics[model_name] = {
                'accuracy': accuracy,
                'f1_score': f1,
                'confusion_matrix': confusion_matrix(self.targets, preds),
                'classification_report': classification_report(self.targets, preds, 
                                                             target_names=self.class_names, 
                                                             output_dict=True)
            }
        
        print("✅ All models evaluated!")
    
    def _get_ground_truth(self):
        """Extract ground truth labels from test loader"""
        self.targets = []
        for _, targets in self.test_loader:
            self.targets.extend(targets.numpy())
    
    def _evaluate_model(self, model):
        """Evaluate a single model"""
        model.eval()
        predictions = []
        probabilities = []
        
        with torch.no_grad():
            for data, _ in self.test_loader:
                data = data.to(self.device)
                outputs = model(data)
                probs = F.softmax(outputs, dim=1)
                _, preds = torch.max(outputs, 1)
                
                predictions.extend(preds.cpu().numpy())
                probabilities.extend(probs.cpu().numpy())
        
        return predictions, probabilities
    
    def plot_model_comparison(self, figsize=(15, 10)):
        """Create comprehensive model comparison visualization"""
        fig = plt.figure(figsize=figsize)
        gs = fig.add_gridspec(3, 3, height_ratios=[1, 1, 1], width_ratios=[1, 1, 1])
        
        # 1. Accuracy comparison bar chart
        ax1 = fig.add_subplot(gs[0, 0])
        model_names = list(self.metrics.keys())
        accuracies = [self.metrics[name]['accuracy'] for name in model_names]
        bars = ax1.bar(model_names, accuracies, color=self.colors[:len(model_names)])
        ax1.set_title('Model Accuracy Comparison', fontsize=14, fontweight='bold')
        ax1.set_ylabel('Accuracy')
        ax1.set_ylim(0, 1)
        
        # Add value labels on bars
        for bar, acc in zip(bars, accuracies):
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{acc:.3f}', ha='center', va='bottom', fontweight='bold')
        
        plt.setp(ax1.get_xticklabels(), rotation=45, ha='right')
        
        # 2. F1-Score comparison
        ax2 = fig.add_subplot(gs[0, 1])
        f1_scores = [self.metrics[name]['f1_score'] for name in model_names]
        bars = ax2.bar(model_names, f1_scores, color=self.colors[:len(model_names)])
        ax2.set_title('F1-Score Comparison', fontsize=14, fontweight='bold')
        ax2.set_ylabel('F1-Score')
        ax2.set_ylim(0, 1)
        
        # Add value labels on bars
        for bar, f1 in zip(bars, f1_scores):
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{f1:.3f}', ha='center', va='bottom', fontweight='bold')
        
        plt.setp(ax2.get_xticklabels(), rotation=45, ha='right')
        
        # 3. Per-class performance heatmap
        ax3 = fig.add_subplot(gs[0, 2])
        per_class_f1 = []
        for model_name in model_names:
            class_f1 = []
            for class_name in self.class_names:
                f1 = self.metrics[model_name]['classification_report'][class_name]['f1-score']
                class_f1.append(f1)
            per_class_f1.append(class_f1)
        
        sns.heatmap(per_class_f1, annot=True, fmt='.3f', cmap='YlOrRd',
                   xticklabels=self.class_names, yticklabels=model_names, ax=ax3)
        ax3.set_title('Per-Class F1-Score', fontsize=14, fontweight='bold')
        
        # 4. Confusion matrices (bottom row)
        for idx, model_name in enumerate(model_names):
            if idx < 3:  # Show max 3 confusion matrices
                ax = fig.add_subplot(gs[1, idx])
                cm = self.metrics[model_name]['confusion_matrix']
                sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                           xticklabels=self.class_names, yticklabels=self.class_names, ax=ax)
                ax.set_title(f'{model_name} Confusion Matrix', fontsize=12, fontweight='bold')
                ax.set_xlabel('Predicted')
                ax.set_ylabel('Actual')
        
        # 5. Model performance radar chart
        ax5 = fig.add_subplot(gs[2, :])
        self._plot_radar_chart(ax5, model_names)
        
        plt.tight_layout()
        plt.savefig('model_comparison_comprehensive.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def _plot_radar_chart(self, ax, model_names):
        """Create radar chart for model performance metrics"""
        # Metrics for radar chart
        metrics_names = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'Macro Avg F1']
        
        angles = np.linspace(0, 2 * np.pi, len(metrics_names), endpoint=False).tolist()
        angles += angles[:1]  # Complete the circle
        
        for idx, model_name in enumerate(model_names):
            metrics_values = [
                self.metrics[model_name]['accuracy'],
                self.metrics[model_name]['classification_report']['weighted avg']['precision'],
                self.metrics[model_name]['classification_report']['weighted avg']['recall'],
                self.metrics[model_name]['f1_score'],
                self.metrics[model_name]['classification_report']['macro avg']['f1-score']
            ]
            metrics_values += metrics_values[:1]  # Complete the circle
            
            ax.plot(angles, metrics_values, 'o-', linewidth=2, 
                   label=model_name, color=self.colors[idx])
            ax.fill(angles, metrics_values, alpha=0.1, color=self.colors[idx])
        
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(metrics_names)
        ax.set_ylim(0, 1)
        ax.set_title('Model Performance Radar Chart', fontsize=14, fontweight='bold')
        ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
        ax.grid(True)
    
    def visualize_predictions_with_images(self, num_samples=20, selected_models=None, 
                                        correct_only=False, incorrect_only=False):
        """Visualize model predictions on actual images"""
        if selected_models is None:
            selected_models = list(self.models.keys())
        
        # Get sample indices
        sample_indices = self._get_sample_indices(num_samples, correct_only, incorrect_only)
        
        # Create visualization
        fig, axes = plt.subplots(len(sample_indices), len(selected_models) + 2, 
                               figsize=(4 * (len(selected_models) + 2), 3 * len(sample_indices)))
        
        if len(sample_indices) == 1:
            axes = axes.reshape(1, -1)
        
        for row_idx, sample_idx in enumerate(sample_indices):
            # Get image and true label
            image, true_label = self._get_image_and_label(sample_idx)
            
            # Display original image
            axes[row_idx, 0].imshow(image)
            axes[row_idx, 0].set_title(f'Original\nTrue: {self.class_names[true_label]}', 
                                     fontsize=10, fontweight='bold')
            axes[row_idx, 0].axis('off')
            
            # Display prediction confidence for each model
            for col_idx, model_name in enumerate(selected_models, 1):
                pred_label = self.predictions[model_name][sample_idx]
                confidence = self.probabilities[model_name][sample_idx][pred_label]
                
                # Color code: green if correct, red if incorrect
                color = 'green' if pred_label == true_label else 'red'
                
                axes[row_idx, col_idx].imshow(image)
                axes[row_idx, col_idx].set_title(
                    f'{model_name}\nPred: {self.class_names[pred_label]}\nConf: {confidence:.3f}',
                    fontsize=10, fontweight='bold', color=color
                )
                axes[row_idx, col_idx].axis('off')
            
            # Show confidence distribution
            if len(selected_models) > 0:
                ax_conf = axes[row_idx, -1]
                model_confidences = []
                model_preds = []
                
                for model_name in selected_models:
                    pred_label = self.predictions[model_name][sample_idx]
                    confidence = self.probabilities[model_name][sample_idx][pred_label]
                    model_confidences.append(confidence)
                    model_preds.append(f"{model_name}\n{self.class_names[pred_label]}")
                
                bars = ax_conf.bar(range(len(selected_models)), model_confidences, 
                                 color=self.colors[:len(selected_models)])
                ax_conf.set_title('Prediction Confidence', fontsize=10, fontweight='bold')
                ax_conf.set_ylabel('Confidence')
                ax_conf.set_ylim(0, 1)
                ax_conf.set_xticks(range(len(selected_models)))
                ax_conf.set_xticklabels(model_preds, fontsize=8, rotation=45, ha='right')
                
                # Add confidence values on bars
                for bar, conf in zip(bars, model_confidences):
                    ax_conf.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                               f'{conf:.3f}', ha='center', va='bottom', fontsize=8)
        
        plt.tight_layout()
        filter_name = "correct" if correct_only else "incorrect" if incorrect_only else "mixed"
        plt.savefig(f'predictions_visualization_{filter_name}.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def _get_sample_indices(self, num_samples, correct_only, incorrect_only):
        """Get sample indices based on filtering criteria"""
        if not correct_only and not incorrect_only:
            return random.sample(range(len(self.targets)), min(num_samples, len(self.targets)))
        
        # Use first model as reference for filtering
        reference_model = list(self.predictions.keys())[0]
        reference_preds = self.predictions[reference_model]
        
        if correct_only:
            correct_indices = [i for i, (pred, true) in enumerate(zip(reference_preds, self.targets)) 
                             if pred == true]
            return random.sample(correct_indices, min(num_samples, len(correct_indices)))
        else:  # incorrect_only
            incorrect_indices = [i for i, (pred, true) in enumerate(zip(reference_preds, self.targets)) 
                               if pred != true]
            return random.sample(incorrect_indices, min(num_samples, len(incorrect_indices)))
    
    def _get_image_and_label(self, index):
        """Get image and label by index from test loader"""
        try:
            # Try to access dataset directly if available
            if hasattr(self.test_loader, 'dataset'):
                dataset = self.test_loader.dataset
                if index < len(dataset):
                    try:
                        # Get the file path and class from dataset
                        if hasattr(dataset, 'samples'):
                            file_path, class_idx = dataset.samples[index]
                            
                            # Try to load image directly from file
                            if os.path.exists(file_path):
                                from PIL import Image
                                pil_image = Image.open(file_path).convert('RGB')
                                
                                # Apply the same transforms as the dataset
                                transform = dataset.transform
                                if transform:
                                    image_tensor = transform(pil_image)
                                else:
                                    # Basic transform if none available
                                    from torchvision import transforms
                                    basic_transform = transforms.Compose([
                                        transforms.Resize((224, 224)),
                                        transforms.ToTensor(),
                                        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                                           std=[0.229, 0.224, 0.225])
                                    ])
                                    image_tensor = basic_transform(pil_image)
                                
                                # Convert tensor to numpy and denormalize
                                image = image_tensor.permute(1, 2, 0).numpy()
                                # Denormalize (assuming ImageNet normalization)
                                mean = np.array([0.485, 0.456, 0.406])
                                std = np.array([0.229, 0.224, 0.225])
                                image = image * std + mean
                                image = np.clip(image, 0, 1)
                                
                                return image, class_idx
                            else:
                                print(f"⚠️ Image file not found: {file_path}")
                        
                        # Fallback: try dataset indexing
                        image_tensor, label = dataset[index]
                        
                        # Convert tensor to numpy and denormalize
                        image = image_tensor.permute(1, 2, 0).numpy()
                        # Denormalize (assuming ImageNet normalization)
                        mean = np.array([0.485, 0.456, 0.406])
                        std = np.array([0.229, 0.224, 0.225])
                        image = image * std + mean
                        image = np.clip(image, 0, 1)
                        
                        return image, label
                        
                    except Exception as e:
                        print(f"⚠️ Dataset access failed for index {index}: {e}")
            
            # Fallback: create a representative placeholder
            if index < len(self.targets):
                label = self.targets[index]
                placeholder = self._create_class_placeholder(label)
                return placeholder, label
            else:
                print(f"⚠️ Index {index} out of range")
                return np.random.rand(224, 224, 3), 0
                
        except Exception as e:
            print(f"⚠️ Error getting image at index {index}: {e}")
            # Fallback - return random image
            return np.random.rand(224, 224, 3), 0
    
    def _create_class_placeholder(self, class_idx):
        """Create a representative placeholder image for a class"""
        # Create a gradient image with class-specific colors
        placeholder = np.zeros((224, 224, 3))
        
        # Use different patterns/colors for each class
        colors = [
            [0.8, 0.2, 0.2],  # Class 0: Red-ish
            [0.2, 0.8, 0.2],  # Class 1: Green-ish  
            [0.2, 0.2, 0.8],  # Class 2: Blue-ish
            [0.8, 0.8, 0.2],  # Class 3: Yellow-ish
            [0.8, 0.2, 0.8],  # Class 4: Magenta-ish
        ]
        
        if class_idx < len(colors):
            base_color = colors[class_idx]
        else:
            base_color = [0.5, 0.5, 0.5]
        
        # Create a gradient pattern
        for i in range(224):
            for j in range(224):
                intensity = 0.3 + 0.7 * (i + j) / (224 * 2)
                placeholder[i, j] = [c * intensity for c in base_color]
        
        # Add class number in the center
        center_y, center_x = 112, 112
        size = 40
        placeholder[center_y-size:center_y+size, center_x-size:center_x+size] = [1, 1, 1]
        
        return placeholder
    
    def plot_class_wise_performance(self, figsize=(15, 10)):
        """Create detailed class-wise performance analysis"""
        num_models = len(self.models)
        fig, axes = plt.subplots(2, 3, figsize=figsize)
        axes = axes.flatten()
        
        # 1. Per-class accuracy
        ax = axes[0]
        class_accuracies = defaultdict(list)
        for model_name in self.models.keys():
            for class_idx, class_name in enumerate(self.class_names):
                class_report = self.metrics[model_name]['classification_report'][class_name]
                class_accuracies[class_name].append(class_report['precision'])
        
        x = np.arange(len(self.class_names))
        width = 0.8 / num_models
        
        for i, model_name in enumerate(self.models.keys()):
            accuracies = [class_accuracies[class_name][i] for class_name in self.class_names]
            ax.bar(x + i * width, accuracies, width, label=model_name, color=self.colors[i])
        
        ax.set_title('Per-Class Precision', fontweight='bold')
        ax.set_xlabel('Classes')
        ax.set_ylabel('Precision')
        ax.set_xticks(x + width * (num_models - 1) / 2)
        ax.set_xticklabels(self.class_names, rotation=45, ha='right')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # 2. Per-class recall
        ax = axes[1]
        class_recalls = defaultdict(list)
        for model_name in self.models.keys():
            for class_idx, class_name in enumerate(self.class_names):
                class_report = self.metrics[model_name]['classification_report'][class_name]
                class_recalls[class_name].append(class_report['recall'])
        
        for i, model_name in enumerate(self.models.keys()):
            recalls = [class_recalls[class_name][i] for class_name in self.class_names]
            ax.bar(x + i * width, recalls, width, label=model_name, color=self.colors[i])
        
        ax.set_title('Per-Class Recall', fontweight='bold')
        ax.set_xlabel('Classes')
        ax.set_ylabel('Recall')
        ax.set_xticks(x + width * (num_models - 1) / 2)
        ax.set_xticklabels(self.class_names, rotation=45, ha='right')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # 3. Per-class F1-score
        ax = axes[2]
        class_f1s = defaultdict(list)
        for model_name in self.models.keys():
            for class_idx, class_name in enumerate(self.class_names):
                class_report = self.metrics[model_name]['classification_report'][class_name]
                class_f1s[class_name].append(class_report['f1-score'])
        
        for i, model_name in enumerate(self.models.keys()):
            f1s = [class_f1s[class_name][i] for class_name in self.class_names]
            ax.bar(x + i * width, f1s, width, label=model_name, color=self.colors[i])
        
        ax.set_title('Per-Class F1-Score', fontweight='bold')
        ax.set_xlabel('Classes')
        ax.set_ylabel('F1-Score')
        ax.set_xticks(x + width * (num_models - 1) / 2)
        ax.set_xticklabels(self.class_names, rotation=45, ha='right')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # 4. Support (number of samples) per class
        ax = axes[3]
        supports = []
        for class_name in self.class_names:
            # Use first model as reference since support is same for all
            first_model = list(self.models.keys())[0]
            support = self.metrics[first_model]['classification_report'][class_name]['support']
            supports.append(support)
        
        bars = ax.bar(self.class_names, supports, color=self.colors[0])
        ax.set_title('Class Distribution (Support)', fontweight='bold')
        ax.set_xlabel('Classes')
        ax.set_ylabel('Number of Samples')
        plt.setp(ax.get_xticklabels(), rotation=45, ha='right')
        
        # Add value labels on bars
        for bar, support in zip(bars, supports):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                   f'{support}', ha='center', va='bottom', fontweight='bold')
        
        # 5. Model agreement analysis
        ax = axes[4]
        if len(self.models) >= 2:
            model_names = list(self.models.keys())
            agreements = []
            
            for i in range(len(model_names)):
                for j in range(i+1, len(model_names)):
                    model1_preds = self.predictions[model_names[i]]
                    model2_preds = self.predictions[model_names[j]]
                    agreement = np.mean(np.array(model1_preds) == np.array(model2_preds))
                    agreements.append(agreement)
            
            if agreements:
                agreement_matrix = np.zeros((len(model_names), len(model_names)))
                idx = 0
                for i in range(len(model_names)):
                    for j in range(i+1, len(model_names)):
                        agreement_matrix[i, j] = agreements[idx]
                        agreement_matrix[j, i] = agreements[idx]
                        idx += 1
                
                # Set diagonal to 1 (self-agreement)
                np.fill_diagonal(agreement_matrix, 1.0)
                
                sns.heatmap(agreement_matrix, annot=True, fmt='.3f', cmap='RdYlBu',
                           xticklabels=model_names, yticklabels=model_names, ax=ax)
                ax.set_title('Model Agreement Matrix', fontweight='bold')
        
        # 6. Error analysis
        ax = axes[5]
        if len(self.models) >= 1:
            model_name = list(self.models.keys())[0]  # Use first model for error analysis
            cm = self.metrics[model_name]['confusion_matrix']
            
            # Calculate error rates for each class
            error_rates = []
            for i in range(len(self.class_names)):
                total_class_samples = np.sum(cm[i, :])
                if total_class_samples > 0:
                    error_rate = (total_class_samples - cm[i, i]) / total_class_samples
                    error_rates.append(error_rate)
                else:
                    error_rates.append(0)
            
            bars = ax.bar(self.class_names, error_rates, color='red', alpha=0.7)
            ax.set_title(f'Error Rates by Class ({model_name})', fontweight='bold')
            ax.set_xlabel('Classes')
            ax.set_ylabel('Error Rate')
            ax.set_ylim(0, max(error_rates) * 1.1 if error_rates else 1)
            plt.setp(ax.get_xticklabels(), rotation=45, ha='right')
            
            # Add value labels on bars
            for bar, error_rate in zip(bars, error_rates):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                       f'{error_rate:.3f}', ha='center', va='bottom', fontweight='bold')
        
        plt.tight_layout()
        plt.savefig('class_wise_performance_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def generate_performance_report(self, save_to_file=True):
        """Generate comprehensive performance report"""
        print("\n" + "="*80)
        print("COMPREHENSIVE MODEL PERFORMANCE REPORT")
        print("="*80)
        
        # Overall performance summary
        summary_data = []
        for model_name in self.models.keys():
            metrics = self.metrics[model_name]
            summary_data.append({
                'Model': model_name,
                'Accuracy': f"{metrics['accuracy']:.4f}",
                'F1-Score (Weighted)': f"{metrics['f1_score']:.4f}",
                'Precision (Macro)': f"{metrics['classification_report']['macro avg']['precision']:.4f}",
                'Recall (Macro)': f"{metrics['classification_report']['macro avg']['recall']:.4f}",
                'F1-Score (Macro)': f"{metrics['classification_report']['macro avg']['f1-score']:.4f}"
            })
        
        summary_df = pd.DataFrame(summary_data)
        print("\nOVERALL PERFORMANCE SUMMARY:")
        print(summary_df.to_string(index=False))
        
        # Per-class performance
        print("\n" + "="*80)
        print("PER-CLASS PERFORMANCE BREAKDOWN")
        print("="*80)
        
        for model_name in self.models.keys():
            print(f"\n{model_name.upper()}:")
            print("-" * 50)
            
            class_data = []
            for class_name in self.class_names:
                class_metrics = self.metrics[model_name]['classification_report'][class_name]
                class_data.append({
                    'Class': class_name,
                    'Precision': f"{class_metrics['precision']:.4f}",
                    'Recall': f"{class_metrics['recall']:.4f}",
                    'F1-Score': f"{class_metrics['f1-score']:.4f}",
                    'Support': f"{class_metrics['support']}"
                })
            
            class_df = pd.DataFrame(class_data)
            print(class_df.to_string(index=False))
        
        if save_to_file:
            # Save summary to CSV
            summary_df.to_csv('model_performance_summary.csv', index=False)
            
            # Save detailed per-class metrics
            detailed_data = []
            for model_name in self.models.keys():
                for class_name in self.class_names:
                    class_metrics = self.metrics[model_name]['classification_report'][class_name]
                    detailed_data.append({
                        'Model': model_name,
                        'Class': class_name,
                        'Precision': class_metrics['precision'],
                        'Recall': class_metrics['recall'],
                        'F1-Score': class_metrics['f1-score'],
                        'Support': class_metrics['support']
                    })
            
            detailed_df = pd.DataFrame(detailed_data)
            detailed_df.to_csv('detailed_class_performance.csv', index=False)
            
            print(f"\n✅ Performance reports saved:")
            print("  - model_performance_summary.csv")
            print("  - detailed_class_performance.csv")
        
        return summary_df
    
    def visualize_class_samples(self, samples_per_class=3, selected_models=None, figsize=None):
        """Visualize random samples from each class with predictions and ground truth"""
        if selected_models is None:
            selected_models = list(self.models.keys())
        
        num_classes = len(self.class_names)
        num_models = len(selected_models)
        
        if figsize is None:
            figsize = (6 * num_models, 4 * num_classes * samples_per_class)
        
        # Get samples for each class
        class_samples = self._get_class_samples(samples_per_class)
        
        # Create figure with subplots for each class
        fig, axes = plt.subplots(
            num_classes * samples_per_class, 
            num_models, 
            figsize=figsize
        )
        
        # Ensure axes is 2D
        if num_classes * samples_per_class == 1:
            axes = axes.reshape(1, -1)
        elif num_models == 1:
            axes = axes.reshape(-1, 1)
        
        row_idx = 0
        for class_idx, class_name in enumerate(self.class_names):
            if class_idx not in class_samples:
                print(f"⚠️ No samples found for {class_name}")
                continue
                
            print(f"Visualizing {len(class_samples[class_idx])} samples for {class_name}")
            
            for sample_idx in class_samples[class_idx]:
                true_label = self.targets[sample_idx]
                
                # Display predictions for each model
                for col_idx, model_name in enumerate(selected_models):
                    ax = axes[row_idx, col_idx]
                    pred_label = self.predictions[model_name][sample_idx]
                    confidence = self.probabilities[model_name][sample_idx][pred_label]
                    
                    # Color code: green if correct, red if incorrect
                    is_correct = pred_label == true_label
                    color = 'green' if is_correct else 'red'
                    status = '✓' if is_correct else '✗'
                    
                    # Create a visual representation
                    self._create_prediction_visual(ax, model_name, class_name, 
                                                 self.class_names[pred_label], 
                                                 confidence, is_correct, status, color)
                
                row_idx += 1
        
        # Add class separators and labels
        for class_idx in range(num_classes):
            start_row = class_idx * samples_per_class
            if start_row < len(axes):
                # Add class label on the left
                fig.text(0.02, 1 - (start_row + samples_per_class/2) / len(axes), 
                        f'{self.class_names[class_idx]}', 
                        rotation=90, fontsize=16, fontweight='bold', 
                        ha='center', va='center')
        
        plt.tight_layout()
        plt.subplots_adjust(left=0.08)
        plt.savefig('class_samples_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return class_samples
    
    def visualize_class_samples_with_images(self, samples_per_class=3, selected_models=None, figsize=None):
        """Visualize random samples from each class with actual images, predictions and ground truth"""
        if selected_models is None:
            selected_models = list(self.models.keys())
        
        num_classes = len(self.class_names)
        num_models = len(selected_models)
        
        if figsize is None:
            figsize = (4 * (num_models + 1), 3 * num_classes * samples_per_class)
        
        # Get samples for each class
        class_samples = self._get_class_samples(samples_per_class)
        
        # Create figure
        total_rows = sum(len(samples) for samples in class_samples.values())
        fig, axes = plt.subplots(total_rows, num_models + 1, figsize=figsize)
        
        # Ensure axes is 2D
        if total_rows == 1:
            axes = axes.reshape(1, -1)
        elif num_models + 1 == 1:
            axes = axes.reshape(-1, 1)
        
        row_idx = 0
        for class_idx, class_name in enumerate(self.class_names):
            if class_idx not in class_samples:
                print(f"⚠️ No samples found for {class_name}")
                continue
                
            print(f"Loading {len(class_samples[class_idx])} images for {class_name}")
            
            for sample_idx in class_samples[class_idx]:
                # Get actual image and true label
                image, true_label = self._get_image_and_label(sample_idx)
                
                # Display original image with ground truth
                ax = axes[row_idx, 0]
                ax.imshow(image)
                ax.set_title(f'Ground Truth\n{class_name}\n(Sample {sample_idx})', 
                           fontsize=9, fontweight='bold', color='blue')
                ax.axis('off')
                
                # Display predictions for each model
                for col_idx, model_name in enumerate(selected_models, 1):
                    ax = axes[row_idx, col_idx]
                    pred_label = self.predictions[model_name][sample_idx]
                    confidence = self.probabilities[model_name][sample_idx][pred_label]
                    
                    # Color code: green if correct, red if incorrect
                    is_correct = pred_label == true_label
                    color = 'green' if is_correct else 'red'
                    status = '✓' if is_correct else '✗'
                    
                    # Show the same image with prediction overlay
                    ax.imshow(image)
                    ax.set_title(
                        f'{model_name} {status}\n{self.class_names[pred_label]}\nConf: {confidence:.3f}',
                        fontsize=9, fontweight='bold', color=color
                    )
                    ax.axis('off')
                
                row_idx += 1
        
        # Add class separators
        current_row = 0
        for class_idx in range(num_classes):
            if class_idx in class_samples:
                class_samples_count = len(class_samples[class_idx])
                # Add class label
                fig.text(0.02, 1 - (current_row + class_samples_count/2) / total_rows, 
                        f'{self.class_names[class_idx]}', 
                        rotation=90, fontsize=14, fontweight='bold', 
                        ha='center', va='center')
                current_row += class_samples_count
        
        plt.tight_layout()
        plt.subplots_adjust(left=0.06)
        plt.savefig('class_samples_with_images.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return class_samples
    
    def _create_prediction_visual(self, ax, model_name, true_class, pred_class, confidence, is_correct, status, color):
        """Create a visual representation of prediction results"""
        # Clear the axis
        ax.clear()
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        
        # Background color based on correctness
        bg_color = 'lightgreen' if is_correct else 'lightcoral'
        ax.add_patch(plt.Rectangle((0, 0), 1, 1, facecolor=bg_color, alpha=0.3))
        
        # Model name at top
        ax.text(0.5, 0.9, model_name, ha='center', va='center', fontsize=12, fontweight='bold')
        
        # Status symbol
        ax.text(0.5, 0.75, status, ha='center', va='center', fontsize=20, fontweight='bold', color=color)
        
        # Ground truth
        ax.text(0.5, 0.6, f'GT: {true_class}', ha='center', va='center', fontsize=10, fontweight='bold', color='blue')
        
        # Prediction
        ax.text(0.5, 0.45, f'Pred: {pred_class}', ha='center', va='center', fontsize=10, fontweight='bold', color=color)
        
        # Confidence
        ax.text(0.5, 0.3, f'Conf: {confidence:.3f}', ha='center', va='center', fontsize=10, fontweight='bold')
        
        # Confidence bar
        bar_width = confidence * 0.8
        ax.add_patch(plt.Rectangle((0.1, 0.1), bar_width, 0.1, facecolor=color, alpha=0.7))
        ax.add_patch(plt.Rectangle((0.1, 0.1), 0.8, 0.1, facecolor='lightgray', alpha=0.3))
        
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['bottom'].set_visible(False)
        ax.spines['left'].set_visible(False)
    
    def _get_class_samples(self, samples_per_class):
        """Get random samples for each class"""
        class_samples = {}
        
        for class_idx in range(len(self.class_names)):
            # Find all indices for this class
            class_indices = [i for i, label in enumerate(self.targets) if label == class_idx]
            
            if class_indices:
                # Randomly sample from this class
                num_samples = min(samples_per_class, len(class_indices))
                selected_indices = random.sample(class_indices, num_samples)
                class_samples[class_idx] = selected_indices
                
        return class_samples

    def plot_confidence_distribution(self, figsize=(15, 10)):
        """Plot confidence distribution analysis"""
        fig, axes = plt.subplots(2, 2, figsize=figsize)
        axes = axes.flatten()
        
        # 1. Overall confidence distribution per model
        ax = axes[0]
        for model_name in self.models.keys():
            model_probs = np.array(self.probabilities[model_name])
            max_confidences = np.max(model_probs, axis=1)
            ax.hist(max_confidences, bins=30, alpha=0.7, label=model_name, density=True)
        
        ax.set_title('Confidence Distribution (Max Probability)', fontweight='bold')
        ax.set_xlabel('Confidence')
        ax.set_ylabel('Density')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # 2. Confidence vs Accuracy
        ax = axes[1]
        for idx, model_name in enumerate(self.models.keys()):
            model_probs = np.array(self.probabilities[model_name])
            max_confidences = np.max(model_probs, axis=1)
            predictions = self.predictions[model_name]
            
            # Bin by confidence and calculate accuracy in each bin
            confidence_bins = np.linspace(0, 1, 11)
            bin_accuracies = []
            bin_centers = []
            
            for i in range(len(confidence_bins) - 1):
                bin_mask = (max_confidences >= confidence_bins[i]) & (max_confidences < confidence_bins[i+1])
                if np.sum(bin_mask) > 0:
                    bin_acc = np.mean(np.array(predictions)[bin_mask] == np.array(self.targets)[bin_mask])
                    bin_accuracies.append(bin_acc)
                    bin_centers.append((confidence_bins[i] + confidence_bins[i+1]) / 2)
            
            ax.plot(bin_centers, bin_accuracies, 'o-', label=model_name, color=self.colors[idx])
        
        ax.plot([0, 1], [0, 1], 'k--', alpha=0.5, label='Perfect Calibration')
        ax.set_title('Reliability Diagram (Confidence vs Accuracy)', fontweight='bold')
        ax.set_xlabel('Confidence')
        ax.set_ylabel('Accuracy')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # 3. Confidence for correct vs incorrect predictions
        ax = axes[2]
        for idx, model_name in enumerate(self.models.keys()):
            model_probs = np.array(self.probabilities[model_name])
            max_confidences = np.max(model_probs, axis=1)
            predictions = np.array(self.predictions[model_name])
            targets = np.array(self.targets)
            
            correct_confidences = max_confidences[predictions == targets]
            incorrect_confidences = max_confidences[predictions != targets]
            
            ax.hist(correct_confidences, bins=20, alpha=0.5, label=f'{model_name} Correct', 
                   color=self.colors[idx], density=True)
            ax.hist(incorrect_confidences, bins=20, alpha=0.5, label=f'{model_name} Incorrect', 
                   color=self.colors[idx], density=True, linestyle='--')
        
        ax.set_title('Confidence: Correct vs Incorrect Predictions', fontweight='bold')
        ax.set_xlabel('Confidence')
        ax.set_ylabel('Density')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # 4. Average confidence per class
        ax = axes[3]
        for idx, model_name in enumerate(self.models.keys()):
            model_probs = np.array(self.probabilities[model_name])
            predictions = np.array(self.predictions[model_name])
            
            class_confidences = []
            for class_idx in range(len(self.class_names)):
                class_mask = predictions == class_idx
                if np.sum(class_mask) > 0:
                    class_conf = np.mean(model_probs[class_mask, class_idx])
                    class_confidences.append(class_conf)
                else:
                    class_confidences.append(0)
            
            x = np.arange(len(self.class_names))
            width = 0.8 / len(self.models)
            ax.bar(x + idx * width, class_confidences, width, 
                  label=model_name, color=self.colors[idx])
        
        ax.set_title('Average Confidence per Class', fontweight='bold')
        ax.set_xlabel('Classes')
        ax.set_ylabel('Average Confidence')
        ax.set_xticks(x + width * (len(self.models) - 1) / 2)
        ax.set_xticklabels(self.class_names, rotation=45, ha='right')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('confidence_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()

def load_models_from_checkpoints(model_paths, device):
    """Load models from checkpoint files"""
    models_dict = {}
    
    for model_name, model_path in model_paths.items():
        if os.path.exists(model_path):
            print(f"Loading {model_name} from {model_path}...")
            try:
                checkpoint = torch.load(model_path, map_location=device)
                
                # Handle different checkpoint formats
                if isinstance(checkpoint, dict):
                    if 'model' in checkpoint:
                        # Full checkpoint with model key
                        model = checkpoint['model']
                    elif 'model_state_dict' in checkpoint:
                        # State dict format - need to recreate model
                        print(f"⚠️ {model_name}: Found state dict, need to recreate model architecture")
                        print("Please provide the model architecture or use a different checkpoint format")
                        continue
                    elif 'state_dict' in checkpoint:
                        # Another state dict format
                        print(f"⚠️ {model_name}: Found state dict, need to recreate model architecture")
                        print("Please provide the model architecture or use a different checkpoint format")
                        continue
                    else:
                        # Assume the checkpoint is the state dict itself
                        print(f"⚠️ {model_name}: Checkpoint appears to be a state dict")
                        print("Need to recreate model architecture. Attempting to load as ViT...")
                        
                        # Try to recreate ViT model for this specific case
                        if model_name.lower() in ['vit', 'vision_transformer', 'transformer']:
                            model = load_vit_from_state_dict(checkpoint, device)
                            if model is not None:
                                models_dict[model_name] = model
                                print(f"✅ {model_name} loaded successfully (recreated ViT)")
                                continue
                        else:
                            print(f"❌ Cannot determine model architecture for {model_name}")
                            continue
                else:
                    # Direct model object (OrderedDict means state dict)
                    if hasattr(checkpoint, 'eval'):
                        model = checkpoint
                    else:
                        print(f"⚠️ {model_name}: Appears to be state dict, attempting to recreate ViT...")
                        if model_name.lower() in ['vit', 'vision_transformer', 'transformer']:
                            model = load_vit_from_state_dict(checkpoint, device)
                            if model is not None:
                                models_dict[model_name] = model
                                print(f"✅ {model_name} loaded successfully (recreated ViT)")
                                continue
                        else:
                            print(f"❌ Cannot determine model architecture for {model_name}")
                            continue
                
                if hasattr(model, 'eval'):
                    model.eval()
                    models_dict[model_name] = model
                    print(f"✅ {model_name} loaded successfully")
                else:
                    print(f"❌ {model_name}: Invalid model object")
                    
            except Exception as e:
                print(f"❌ Failed to load {model_name}: {e}")
                print(f"Error details: {type(e).__name__}")
        else:
            print(f"❌ Model file not found: {model_path}")
    
    return models_dict

def create_vit_model(device):
    """Create a ViT model architecture for loading state dict"""
    try:
        import timm
        # Create the same ViT model used in training
        model = timm.create_model('vit_base_patch16_224', pretrained=False, num_classes=5)
        model = model.to(device)
        return model
    except ImportError:
        print("❌ timm not available. Cannot recreate ViT model.")
        return None
    except Exception as e:
        print(f"❌ Failed to create ViT model: {e}")
        return None

def load_vit_from_state_dict(state_dict, device):
    """Load ViT model from state dict with proper key handling"""
    try:
        # Create the model
        model = create_vit_model(device)
        if model is None:
            return None
        
        # Check if state dict has 'vit.' prefix
        sample_key = list(state_dict.keys())[0]
        if sample_key.startswith('vit.'):
            print("State dict has 'vit.' prefix, creating wrapper...")
            # Create a wrapper class to match the saved structure
            class VitWrapper(torch.nn.Module):
                def __init__(self, vit_model):
                    super().__init__()
                    self.vit = vit_model
                
                def forward(self, x):
                    return self.vit(x)
            
            wrapper = VitWrapper(model)
            wrapper.load_state_dict(state_dict)
            wrapper.eval()
            return wrapper
        else:
            # Direct loading
            model.load_state_dict(state_dict)
            model.eval()
            return model
            
    except Exception as e:
        print(f"❌ Failed to load ViT from state dict: {e}")
        return None

def load_test_data(test_data_path):
    """Load test data from directory or pickle file"""
    try:
        from torchvision import transforms
        from torch.utils.data import DataLoader
        import pickle
        
        # If it's a pickle file, load directly
        if test_data_path.endswith('.pkl') or test_data_path.endswith('.pickle'):
            print(f"Loading test data from pickle file: {test_data_path}")
            with open(test_data_path, 'rb') as f:
                test_loader = pickle.load(f)
            return test_loader
        
        # If it's a directory, create dataset and loader
        if os.path.isdir(test_data_path):
            print(f"Creating test dataset from directory: {test_data_path}")
            from torchvision.datasets import ImageFolder
            
            # Define the same transforms used in training
            test_transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                   std=[0.229, 0.224, 0.225])
            ])
            
            test_dataset = ImageFolder(root=test_data_path, transform=test_transform)
            # Use num_workers=0 to avoid file access issues on Windows
            test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False, num_workers=0)
            
            print(f"✅ Test dataset loaded: {len(test_dataset)} samples")
            print(f"Classes found: {test_dataset.classes}")
            return test_loader
        
        print(f"❌ Invalid test data path: {test_data_path}")
        return None
        
    except Exception as e:
        print(f"❌ Failed to load test data: {e}")
        print(f"Error details: {type(e).__name__}: {str(e)}")
        return None

def parse_arguments():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description="Crystal Classification Model Performance Visualization Tool",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic visualization with all available visualizations
  python visualization_script.py --models vit=models/vit_best.pth --test-data path/to/test

  # Specific visualizations only
  python visualization_script.py --models vit=models/vit_best.pth efficientnet=models/eff_best.pth \
    --visualizations comparison class_wise confidence --num-samples 15

  # Show only correct predictions
  python visualization_script.py --models ensemble=models/ensemble.pth \
    --visualizations predictions --prediction-filter correct --num-samples 10

  # Custom output directory and class names
  python visualization_script.py --models vit=models/vit.pth \
    --output-dir results/viz --class-names "Crystal A" "Crystal B" "Crystal C" "Crystal D" "Crystal E"
        """
    )
    
    # Model configuration
    parser.add_argument('--models', nargs='+', required=True,
                       help='Model specifications in format name=path (e.g., vit=models/vit_best.pth)')
    
    parser.add_argument('--test-data', type=str, required=True,
                       help='Path to test data directory or test loader pickle file')
    
    # Visualization selection
    parser.add_argument('--visualizations', nargs='+', 
                       choices=['all', 'comparison', 'predictions', 'class_wise', 'confidence', 'report', 'class_samples', 'class_images'],
                       default=['all'],
                       help='Which visualizations to generate (default: all)')
    
    # Prediction visualization options
    parser.add_argument('--num-samples', type=int, default=12,
                       help='Number of sample images to show in predictions visualization (default: 12)')
    
    parser.add_argument('--prediction-filter', choices=['all', 'correct', 'incorrect'], default='all',
                       help='Filter predictions to show (default: all)')
    
    parser.add_argument('--selected-models', nargs='+',
                       help='Specific models to include in predictions visualization (default: all loaded models)')
    
    parser.add_argument('--samples-per-class', type=int, default=3,
                       help='Number of sample images to show per class in class_samples visualization (default: 3)')
    
    # Output configuration
    parser.add_argument('--output-dir', type=str, default='.',
                       help='Output directory for generated visualizations (default: current directory)')
    
    parser.add_argument('--class-names', nargs='+',
                       default=['Class 0 (01)', 'Class 1 (3)', 'Class 2 (4)', 'Class 3 (7)', 'Class 4 (8)'],
                       help='Class names for visualization labels')
    
    parser.add_argument('--figsize', nargs=2, type=int, default=[15, 10],
                       help='Figure size for visualizations (width height, default: 15 10)')
    
    parser.add_argument('--device', type=str, default='auto',
                       help='Device to use for model inference (auto, cuda, cpu, default: auto)')
    
    parser.add_argument('--save-format', choices=['png', 'pdf', 'svg'], default='png',
                       help='Output format for visualizations (default: png)')
    
    parser.add_argument('--dpi', type=int, default=300,
                       help='DPI for saved figures (default: 300)')
    
    parser.add_argument('--no-show', action='store_true',
                       help='Do not display plots, only save them')
    
    parser.add_argument('--config', type=str,
                       help='JSON config file with visualization parameters')
    
    return parser.parse_args()

def load_config(config_path):
    """Load configuration from JSON file"""
    with open(config_path, 'r') as f:
        return json.load(f)

def main():
    """Main function for command line usage"""
    args = parse_arguments()
    
    # Load config if provided
    if args.config and os.path.exists(args.config):
        config = load_config(args.config)
        # Override args with config values where applicable
        for key, value in config.items():
            if hasattr(args, key):
                setattr(args, key, value)
    
    # Setup output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Determine device
    if args.device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    else:
        device = args.device
    
    print(f"🎨 Crystal Classification Visualization Tool")
    print(f"Using device: {device}")
    print(f"Output directory: {output_dir}")
    
    # Parse model specifications
    model_paths = {}
    for model_spec in args.models:
        if '=' in model_spec:
            name, path = model_spec.split('=', 1)
            model_paths[name] = path
        else:
            print(f"❌ Invalid model specification: {model_spec}. Use format name=path")
            return
    
    # Load models
    print(f"\n📥 Loading {len(model_paths)} models...")
    models_dict = load_models_from_checkpoints(model_paths, device)
    
    if not models_dict:
        print("❌ No models loaded successfully. Exiting.")
        return
    
    # Load test data
    print(f"\n📊 Loading test data from {args.test_data}...")
    test_loader = load_test_data(args.test_data)
    
    if test_loader is None:
        print("❌ Could not load test data.")
        print("For now, showing demo usage instead...")
        demo_usage_with_crystal_models()
        return
    
    # Initialize visualizer
    visualizer = ModelPerformanceVisualizer(
        models_dict=models_dict,
        test_loader=test_loader,
        class_names=args.class_names,
        device=device
    )
    
    # Configure matplotlib for non-interactive mode if requested
    if args.no_show:
        plt.ioff()
        plt.switch_backend('Agg')
    
    # Evaluate all models
    print(f"\n🔍 Evaluating {len(models_dict)} models...")
    visualizer.evaluate_all_models()
    
    # Change to output directory for saving files
    original_dir = os.getcwd()
    os.chdir(output_dir)
    
    try:
        # Generate selected visualizations
        if 'all' in args.visualizations or 'comparison' in args.visualizations:
            print("📊 Creating model comparison visualization...")
            visualizer.plot_model_comparison(figsize=tuple(args.figsize))
            if not args.no_show:
                plt.show()
        
        if 'all' in args.visualizations or 'predictions' in args.visualizations:
            if args.num_samples > 0:
                print("🖼️ Creating predictions visualization...")
                selected_models = args.selected_models if args.selected_models else list(models_dict.keys())
                
                try:
                    if args.prediction_filter == 'all':
                        visualizer.visualize_predictions_with_images(
                            num_samples=args.num_samples,
                            selected_models=selected_models
                        )
                    elif args.prediction_filter == 'correct':
                        visualizer.visualize_predictions_with_images(
                            num_samples=args.num_samples,
                            selected_models=selected_models,
                            correct_only=True
                        )
                    elif args.prediction_filter == 'incorrect':
                        visualizer.visualize_predictions_with_images(
                            num_samples=args.num_samples,
                            selected_models=selected_models,
                            incorrect_only=True
                        )
                    
                    if not args.no_show:
                        plt.show()
                except Exception as e:
                    print(f"⚠️ Prediction visualization failed: {e}")
                    print("Continuing with other visualizations...")
            else:
                print("🖼️ Skipping predictions visualization (num_samples=0)")
        
        if 'all' in args.visualizations or 'class_wise' in args.visualizations:
            print("📈 Creating class-wise performance analysis...")
            visualizer.plot_class_wise_performance(figsize=tuple(args.figsize))
            if not args.no_show:
                plt.show()
        
        if 'all' in args.visualizations or 'confidence' in args.visualizations:
            print("🎯 Creating confidence distribution analysis...")
            visualizer.plot_confidence_distribution(figsize=tuple(args.figsize))
            if not args.no_show:
                plt.show()
        
        if 'all' in args.visualizations or 'class_samples' in args.visualizations:
            print("🖼️ Creating class samples visualization...")
            selected_models = args.selected_models if args.selected_models else list(models_dict.keys())
            try:
                visualizer.visualize_class_samples(
                    samples_per_class=args.samples_per_class,
                    selected_models=selected_models
                )
                if not args.no_show:
                    plt.show()
            except Exception as e:
                print(f"⚠️ Class samples visualization failed: {e}")
                print("Continuing with other visualizations...")
        
        if 'all' in args.visualizations or 'class_images' in args.visualizations:
            print("🖼️ Creating class samples with actual images...")
            selected_models = args.selected_models if args.selected_models else list(models_dict.keys())
            try:
                visualizer.visualize_class_samples_with_images(
                    samples_per_class=args.samples_per_class,
                    selected_models=selected_models
                )
                if not args.no_show:
                    plt.show()
            except Exception as e:
                print(f"⚠️ Class images visualization failed: {e}")
                print("Continuing with other visualizations...")
        
        if 'all' in args.visualizations or 'report' in args.visualizations:
            print("📋 Generating comprehensive performance report...")
            summary_df = visualizer.generate_performance_report()
    
    finally:
        # Return to original directory
        os.chdir(original_dir)
    
    print(f"\n✅ Visualization complete! Files saved to: {output_dir}")
    
    # List generated files
    generated_files = list(output_dir.glob(f"*.{args.save_format}")) + list(output_dir.glob("*.csv"))
    if generated_files:
        print("\n📁 Generated files:")
        for file in generated_files:
            print(f"  - {file.name}")

def demo_usage_with_crystal_models():
    """
    Demo function showing how to use the visualization script with crystal classification models
    This function shows the exact integration with the crystal classification system
    """
    print("🎨 Crystal Classification Visualization Demo")
    print("="*50)
    
    print("""
    COMMAND LINE USAGE:
    ==================
    
    # Basic usage with multiple models
    python visualization_script.py \\
        --models vit=models/vit_best.pth efficientnet=models/efficientnet_best.pth \\
        --test-data path/to/TEST_DATA \\
        --output-dir results/visualizations
    
         # Specific visualizations only
     python visualization_script.py \\
         --models ensemble=models/ensemble_best.pth \\
         --test-data path/to/TEST_DATA \\
         --visualizations comparison class_wise class_samples \\
         --num-samples 20 \\
         --samples-per-class 4 \\
         --figsize 20 12
    
    # Show only correct predictions with custom class names
    python visualization_script.py \\
        --models vit=models/vit_best.pth convnext=models/convnext_best.pth \\
        --test-data path/to/TEST_DATA \\
        --visualizations predictions \\
        --prediction-filter correct \\
        --class-names "Cubic" "Tetragonal" "Orthorhombic" "Hexagonal" "Trigonal" \\
        --selected-models vit
    
    # Non-interactive mode (save only, don't display)
    python visualization_script.py \\
        --models vit=models/vit_best.pth \\
        --test-data path/to/TEST_DATA \\
        --no-show \\
        --save-format pdf \\
        --dpi 600
    
         # Show class samples with predictions for each class
     python visualization_script.py \\
         --models vit=models/vit_best.pth \\
         --test-data path/to/TEST_DATA \\
         --visualizations class_samples \\
         --samples-per-class 5 \\
         --selected-models vit
     
     # Show actual crystal images with predictions
     python visualization_script.py \\
         --models vit=models/vit_best.pth \\
         --test-data path/to/TEST_DATA \\
         --visualizations class_images \\
         --samples-per-class 3
     
     # Using a configuration file
     python visualization_script.py --config viz_config.json
    
    PROGRAMMATIC USAGE:
    ===================
    
    # After training models with the crystal classification system
    from visualization_script import ModelPerformanceVisualizer
    
    # Assume you have trained models from new_2.py
    # results, classifier = main()  # from new_2.py
    
    # Create models dictionary
    models_dict = {
        'Vision Transformer': classifier.models['vit'],
        'EfficientNetV2': classifier.models['efficientnet'], 
        'ConvNeXt': classifier.models['convnext'],
        'Ensemble': classifier.ensemble
    }
    
    # Initialize visualizer
    visualizer = ModelPerformanceVisualizer(
        models_dict=models_dict,
        test_loader=test_loader,  # Your test data loader
        class_names=['Class 0 (01)', 'Class 1 (3)', 'Class 2 (4)', 'Class 3 (7)', 'Class 4 (8)'],
        device='cuda' if torch.cuda.is_available() else 'cpu'
    )
    
    # Evaluate all models
    visualizer.evaluate_all_models()
    
         # Generate all visualizations
     visualizer.plot_model_comparison()
     visualizer.visualize_predictions_with_images(num_samples=12)
     visualizer.visualize_class_samples(samples_per_class=3)  # New feature!
     visualizer.plot_class_wise_performance()
     visualizer.plot_confidence_distribution()
     summary_df = visualizer.generate_performance_report()
    
    SAMPLE CONFIG FILE (viz_config.json):
    ====================================
    {
        "models": ["vit=models/vit_best.pth", "efficientnet=models/eff_best.pth"],
        "test_data": "path/to/TEST_DATA",
        "visualizations": ["comparison", "predictions", "class_wise"],
        "num_samples": 15,
        "prediction_filter": "all",
        "output_dir": "results/viz",
        "class_names": ["Class A", "Class B", "Class C", "Class D", "Class E"],
        "figsize": [18, 12],
        "save_format": "png",
        "dpi": 300,
        "no_show": false
    }
    """)

if __name__ == "__main__":
    main() 