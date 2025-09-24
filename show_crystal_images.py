"""
Simple script to display crystal images with ViT model predictions
"""

import os
import random
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torchvision import transforms

def load_vit_model(model_path, device):
    """Load the ViT model from checkpoint"""
    try:
        import timm
        
        # Create ViT model
        model = timm.create_model('vit_base_patch16_224', pretrained=False, num_classes=5)
        
        # Load checkpoint
        checkpoint = torch.load(model_path, map_location=device)
        
        # Create wrapper to match saved structure
        class VitWrapper(torch.nn.Module):
            def __init__(self, vit_model):
                super().__init__()
                self.vit = vit_model
            
            def forward(self, x):
                return self.vit(x)
        
        wrapper = VitWrapper(model)
        wrapper.load_state_dict(checkpoint)
        wrapper.eval()
        wrapper = wrapper.to(device)
        
        return wrapper
    except Exception as e:
        print(f"Error loading model: {e}")
        return None

def get_random_samples_per_class(test_data_dir, samples_per_class=2):
    """Get random image files from each class directory"""
    class_samples = {}
    class_names = ['Class 0 (01)', 'Class 1 (3)', 'Class 2 (4)', 'Class 3 (7)', 'Class 4 (8)']
    
    for class_idx in range(5):
        class_dir = os.path.join(test_data_dir, str(class_idx))
        if os.path.exists(class_dir):
            image_files = [f for f in os.listdir(class_dir) if f.lower().endswith('.jpg')]
            if image_files:
                selected_files = random.sample(image_files, min(samples_per_class, len(image_files)))
                class_samples[class_idx] = [(os.path.join(class_dir, f), class_names[class_idx]) for f in selected_files]
    
    return class_samples

def predict_image(model, image_path, device):
    """Predict class for a single image"""
    try:
        # Load and preprocess image
        image = Image.open(image_path).convert('RGB')
        
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        image_tensor = transform(image).unsqueeze(0).to(device)
        
        # Predict
        with torch.no_grad():
            outputs = model(image_tensor)
            probabilities = F.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)
        
        return predicted.item(), confidence.item(), probabilities.squeeze().cpu().numpy()
    
    except Exception as e:
        print(f"Error predicting image {image_path}: {e}")
        return None, None, None

def visualize_crystal_predictions(model_path, test_data_dir, samples_per_class=2):
    """Create visualization of crystal images with predictions"""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # Load model
    print("Loading ViT model...")
    model = load_vit_model(model_path, device)
    if model is None:
        return
    
    # Get random samples
    print("Getting random samples...")
    class_samples = get_random_samples_per_class(test_data_dir, samples_per_class)
    
    class_names = ['Class 0 (01)', 'Class 1 (3)', 'Class 2 (4)', 'Class 3 (7)', 'Class 4 (8)']
    
    # Create visualization
    total_samples = sum(len(samples) for samples in class_samples.values())
    fig, axes = plt.subplots(total_samples, 2, figsize=(10, 4 * total_samples))
    
    if total_samples == 1:
        axes = axes.reshape(1, -1)
    
    row_idx = 0
    for class_idx in range(5):
        if class_idx not in class_samples:
            continue
            
        print(f"Processing {class_names[class_idx]}:")
        
        for image_path, class_name in class_samples[class_idx]:
            print(f"  Processing: {os.path.basename(image_path)}")
            
            # Load original image
            try:
                original_image = Image.open(image_path).convert('RGB')
                original_array = np.array(original_image)
                
                # Get prediction
                pred_class, confidence, probabilities = predict_image(model, image_path, device)
                
                if pred_class is not None:
                    # Display original image
                    axes[row_idx, 0].imshow(original_array)
                    axes[row_idx, 0].set_title(f'Ground Truth: {class_name}', 
                                             fontsize=12, fontweight='bold', color='blue')
                    axes[row_idx, 0].axis('off')
                    
                    # Display prediction result
                    is_correct = pred_class == class_idx
                    color = 'green' if is_correct else 'red'
                    status = '✓ CORRECT' if is_correct else '✗ INCORRECT'
                    
                    axes[row_idx, 1].imshow(original_array)
                    axes[row_idx, 1].set_title(
                        f'Prediction: {class_names[pred_class]}\n{status}\nConfidence: {confidence:.3f}',
                        fontsize=12, fontweight='bold', color=color
                    )
                    axes[row_idx, 1].axis('off')
                    
                    print(f"    GT: {class_name} | Pred: {class_names[pred_class]} | {status}")
                    
                else:
                    # Show error
                    axes[row_idx, 0].imshow(original_array)
                    axes[row_idx, 0].set_title(f'Ground Truth: {class_name}', 
                                             fontsize=12, fontweight='bold', color='blue')
                    axes[row_idx, 0].axis('off')
                    
                    axes[row_idx, 1].text(0.5, 0.5, 'Prediction Failed', ha='center', va='center', 
                                         fontsize=14, color='red')
                    axes[row_idx, 1].set_title('Error', fontsize=12, color='red')
                    axes[row_idx, 1].axis('off')
                
            except Exception as e:
                print(f"    Error loading image: {e}")
                
            row_idx += 1
    
    plt.tight_layout()
    plt.savefig('crystal_images_with_predictions.png', dpi=300, bbox_inches='tight')
    print("✅ Visualization saved and displayed!")
    plt.show()

if __name__ == "__main__":
    model_path = "best_vit_crystal.pth"
    test_data_dir = "TEST_DATA"
    samples_per_class = 2
    
    print("🔬 Crystal Classification Image Viewer")
    print("=" * 50)
    
    visualize_crystal_predictions(model_path, test_data_dir, samples_per_class) 