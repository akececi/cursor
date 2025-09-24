"""
Advanced Data Utilities for Crystal Image Classification
Specialized preprocessing and augmentation techniques for microscopic crystal images
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, ImageEnhance, ImageFilter
import albumentations as A
from albumentations.pytorch import ToTensorV2
from skimage import exposure, filters, morphology
from scipy import ndimage
import random

class CrystalImageProcessor:
    """Advanced image processing utilities for crystal images"""
    
    def __init__(self):
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        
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
    
    def adaptive_histogram_equalization(self, image):
        """Apply adaptive histogram equalization using skimage"""
        if len(image.shape) == 3:
            # Process each channel separately
            for i in range(3):
                image[:,:,i] = exposure.equalize_adapthist(
                    image[:,:,i], 
                    clip_limit=0.03
                )
        else:
            image = exposure.equalize_adapthist(image, clip_limit=0.03)
        return (image * 255).astype(np.uint8)
    
    def noise_reduction_advanced(self, image):
        """Advanced noise reduction for microscopy artifacts"""
        # Multiple noise reduction techniques
        
        # 1. Bilateral filter for edge-preserving smoothing
        denoised = cv2.bilateralFilter(image, 9, 75, 75)
        
        # 2. Non-local means denoising for better texture preservation
        if len(image.shape) == 3:
            denoised = cv2.fastNlMeansDenoisingColored(denoised, None, 10, 10, 7, 21)
        else:
            denoised = cv2.fastNlMeansDenoising(denoised, None, 10, 7, 21)
        
        # 3. Median filter for salt-and-pepper noise
        denoised = cv2.medianBlur(denoised, 3)
        
        return denoised
    
    def edge_enhancement(self, image):
        """Enhance edges for better crystal boundary detection"""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image.copy()
        
        # Laplacian edge detection
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        laplacian = np.absolute(laplacian)
        laplacian = np.uint8(laplacian)
        
        # Combine original with edge-enhanced version
        if len(image.shape) == 3:
            enhanced = image.copy()
            for i in range(3):
                enhanced[:,:,i] = cv2.addWeighted(image[:,:,i], 0.8, laplacian, 0.2, 0)
        else:
            enhanced = cv2.addWeighted(image, 0.8, laplacian, 0.2, 0)
        
        return enhanced
    
    def crystal_specific_morphology(self, image):
        """Apply morphological operations specific to crystal structures"""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image.copy()
        
        # Define morphological kernels for crystal-like structures
        kernel_diamond = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5,5))
        kernel_cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (3,3))
        
        # Opening to remove small artifacts
        opened = cv2.morphologyEx(gray, cv2.MORPH_OPEN, kernel_diamond)
        
        # Closing to fill small gaps in crystal structures
        closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel_cross)
        
        # Apply back to original image
        if len(image.shape) == 3:
            result = image.copy()
            mask = closed / 255.0
            for i in range(3):
                result[:,:,i] = image[:,:,i] * mask + image[:,:,i] * 0.1 * (1 - mask)
        else:
            result = closed
        
        return result.astype(np.uint8)
    
    def illumination_correction(self, image):
        """Correct uneven illumination common in microscopy"""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image.copy()
        
        # Estimate illumination using Gaussian blur
        illumination = cv2.GaussianBlur(gray, (0, 0), sigmaX=50, sigmaY=50)
        
        # Correct illumination
        corrected_gray = cv2.divide(gray, illumination, scale=255)
        
        if len(image.shape) == 3:
            # Apply correction to all channels proportionally
            correction_factor = corrected_gray.astype(np.float32) / (gray.astype(np.float32) + 1e-6)
            result = image.copy().astype(np.float32)
            for i in range(3):
                result[:,:,i] *= correction_factor
            result = np.clip(result, 0, 255).astype(np.uint8)
        else:
            result = corrected_gray
        
        return result

class CrystalAugmentations:
    """Crystal-specific data augmentation strategies"""
    
    @staticmethod
    def get_training_augmentations(image_size=224, probability=0.8):
        """Get comprehensive training augmentations for crystal images"""
        
        return A.Compose([
            # Geometric transformations - important for crystals
            A.Resize(int(image_size * 1.15), int(image_size * 1.15)),
            A.RandomCrop(image_size, image_size),
            
            # Crystal-specific rotations (crystals can appear in any orientation)
            A.Rotate(limit=360, p=0.9, border_mode=cv2.BORDER_REFLECT),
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
                brightness_limit=0.3, 
                contrast_limit=0.3, 
                p=0.7
            ),
            A.RandomGamma(gamma_limit=(80, 120), p=0.5),
            A.CLAHE(clip_limit=4.0, tile_grid_size=(8, 8), p=0.5),
            
            # Focus and blur effects
            A.OneOf([
                A.GaussianBlur(blur_limit=(1, 3), p=0.5),
                A.MotionBlur(blur_limit=(3, 7), p=0.3),
                A.MedianBlur(blur_limit=3, p=0.2),
            ], p=0.4),
            
            # Noise patterns common in microscopy
            A.OneOf([
                A.GaussNoise(var_limit=(10.0, 50.0), p=0.5),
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
            A.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
            ToTensorV2()
        ])
    
    @staticmethod
    def get_validation_augmentations(image_size=224):
        """Get validation/test augmentations (minimal processing)"""
        
        return A.Compose([
            A.Resize(image_size, image_size),
            A.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
            ToTensorV2()
        ])
    
    @staticmethod
    def get_tta_augmentations(image_size=224):
        """Get Test Time Augmentation (TTA) transforms"""
        
        tta_transforms = [
            # Original
            A.Compose([
                A.Resize(image_size, image_size),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2()
            ]),
            
            # Horizontal flip
            A.Compose([
                A.Resize(image_size, image_size),
                A.HorizontalFlip(p=1.0),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2()
            ]),
            
            # Vertical flip
            A.Compose([
                A.Resize(image_size, image_size),
                A.VerticalFlip(p=1.0),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2()
            ]),
            
            # 90 degree rotation
            A.Compose([
                A.Resize(image_size, image_size),
                A.Rotate(limit=90, p=1.0),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2()
            ]),
        ]
        
        return tta_transforms

class DatasetAnalyzer:
    """Analyze crystal image dataset for optimal preprocessing"""
    
    def __init__(self):
        self.stats = {}
    
    def analyze_dataset(self, image_paths, sample_size=100):
        """Analyze dataset characteristics"""
        
        if len(image_paths) > sample_size:
            sample_paths = random.sample(image_paths, sample_size)
        else:
            sample_paths = image_paths
        
        brightness_values = []
        contrast_values = []
        sizes = []
        
        print(f"Analyzing {len(sample_paths)} images...")
        
        for path in sample_paths:
            try:
                image = cv2.imread(path)
                if image is not None:
                    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                    
                    # Image size
                    sizes.append(image.shape[:2])
                    
                    # Brightness (mean intensity)
                    brightness = np.mean(image)
                    brightness_values.append(brightness)
                    
                    # Contrast (standard deviation)
                    contrast = np.std(image)
                    contrast_values.append(contrast)
                    
            except Exception as e:
                print(f"Error processing {path}: {e}")
        
        self.stats = {
            'num_samples': len(sample_paths),
            'mean_brightness': np.mean(brightness_values),
            'std_brightness': np.std(brightness_values),
            'mean_contrast': np.mean(contrast_values),
            'std_contrast': np.std(contrast_values),
            'common_sizes': self._find_common_sizes(sizes),
            'brightness_range': (np.min(brightness_values), np.max(brightness_values)),
            'contrast_range': (np.min(contrast_values), np.max(contrast_values))
        }
        
        return self.stats
    
    def _find_common_sizes(self, sizes):
        """Find most common image sizes"""
        size_counts = {}
        for size in sizes:
            key = f"{size[0]}x{size[1]}"
            size_counts[key] = size_counts.get(key, 0) + 1
        
        return sorted(size_counts.items(), key=lambda x: x[1], reverse=True)[:5]
    
    def plot_analysis(self):
        """Plot dataset analysis results"""
        if not self.stats:
            print("No analysis data available. Run analyze_dataset first.")
            return
        
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
        
        # Brightness distribution (placeholder)
        ax1.hist([self.stats['mean_brightness']], bins=20, alpha=0.7)
        ax1.set_title('Brightness Distribution')
        ax1.set_xlabel('Mean Brightness')
        ax1.set_ylabel('Frequency')
        
        # Contrast distribution (placeholder)
        ax2.hist([self.stats['mean_contrast']], bins=20, alpha=0.7)
        ax2.set_title('Contrast Distribution')
        ax2.set_xlabel('Standard Deviation (Contrast)')
        ax2.set_ylabel('Frequency')
        
        # Common image sizes
        sizes, counts = zip(*self.stats['common_sizes'])
        ax3.bar(range(len(sizes)), counts)
        ax3.set_title('Most Common Image Sizes')
        ax3.set_xlabel('Size')
        ax3.set_ylabel('Count')
        ax3.set_xticks(range(len(sizes)))
        ax3.set_xticklabels(sizes, rotation=45)
        
        # Summary statistics
        ax4.text(0.1, 0.8, f"Dataset Analysis Summary:", fontsize=14, fontweight='bold')
        ax4.text(0.1, 0.7, f"Samples analyzed: {self.stats['num_samples']}")
        ax4.text(0.1, 0.6, f"Mean brightness: {self.stats['mean_brightness']:.2f}")
        ax4.text(0.1, 0.5, f"Mean contrast: {self.stats['mean_contrast']:.2f}")
        ax4.text(0.1, 0.4, f"Brightness range: {self.stats['brightness_range'][0]:.1f} - {self.stats['brightness_range'][1]:.1f}")
        ax4.text(0.1, 0.3, f"Contrast range: {self.stats['contrast_range'][0]:.1f} - {self.stats['contrast_range'][1]:.1f}")
        ax4.set_xlim(0, 1)
        ax4.set_ylim(0, 1)
        ax4.axis('off')
        
        plt.tight_layout()
        plt.savefig('dataset_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return self.stats
    
    def recommend_preprocessing(self):
        """Recommend preprocessing based on dataset analysis"""
        if not self.stats:
            print("No analysis data available. Run analyze_dataset first.")
            return
        
        recommendations = []
        
        # Brightness recommendations
        if self.stats['mean_brightness'] < 100:
            recommendations.append("Dataset appears dark - consider brightness augmentation")
        elif self.stats['mean_brightness'] > 180:
            recommendations.append("Dataset appears bright - consider darker augmentations")
        
        # Contrast recommendations
        if self.stats['mean_contrast'] < 30:
            recommendations.append("Low contrast detected - apply contrast enhancement")
        
        # Size recommendations
        most_common_size = self.stats['common_sizes'][0][0]
        recommendations.append(f"Most common size: {most_common_size} - consider this for input size")
        
        print("\nPreprocessing Recommendations:")
        print("="*50)
        for i, rec in enumerate(recommendations, 1):
            print(f"{i}. {rec}")
        
        return recommendations 