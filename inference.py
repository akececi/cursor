import os
import cv2
import torch
import numpy as np
from detectron2.engine import DefaultPredictor
from detectron2.config import get_cfg
from detectron2.utils.visualizer import Visualizer
from detectron2.data import MetadataCatalog
from detectron2 import model_zoo
import argparse

class RockCrystalClassifier:
    """
    Class for classifying rock crystal images using trained Detectron2 model
    """
    
    def __init__(self, model_path, config_path=None, confidence_threshold=0.01):
        """
        Initialize the classifier
        
        Args:
            model_path: Path to the trained model weights
            config_path: Path to the configuration file (optional)
            confidence_threshold: Minimum confidence for predictions
        """
        self.cfg = get_cfg()
        
        # Load configuration
        if config_path and os.path.exists(config_path):
            self.cfg.merge_from_file(config_path)
        else:
            # Use default configuration
            self.cfg.merge_from_file(model_zoo.get_config_file("COCO-Detection/faster_rcnn_R_50_FPN_3x.yaml"))
            self.cfg.MODEL.ROI_HEADS.NUM_CLASSES = 5
        
        # Set model weights
        self.cfg.MODEL.WEIGHTS = model_path
        self.cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = confidence_threshold
        
        # Create predictor
        self.predictor = DefaultPredictor(self.cfg)
        
        # Class names
        self.class_names = ["class_01", "class_3", "class_4", "class_7", "class_8"]
        
        print(f"Model loaded from: {model_path}")
        print(f"Confidence threshold: {confidence_threshold}")
    
    def classify_image(self, image_path, save_result=True, output_dir="results"):
        """
        Classify a single image
        
        Args:
            image_path: Path to the image file
            save_result: Whether to save the result image
            output_dir: Directory to save results
            
        Returns:
            Dictionary with classification results
        """
        # Read image
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")
        
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not read image: {image_path}")
        
        # Make prediction
        outputs = self.predictor(image)
        
        # Process results
        instances = outputs["instances"].to("cpu")
        
        # Get predictions
        boxes = instances.pred_boxes.tensor.numpy()
        scores = instances.scores.numpy()
        classes = instances.pred_classes.numpy()
        
        print(f"Image: {image_path}, Scores: {scores}")
        
        # Prepare results
        results = {
            "image_path": image_path,
            "predictions": []
        }
        
        for i in range(len(scores)):
            if scores[i] > self.cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST:
                prediction = {
                    "class_id": int(classes[i]),
                    "class_name": self.class_names[int(classes[i])],
                    "confidence": float(scores[i]),
                    "bbox": boxes[i].tolist()
                }
                results["predictions"].append(prediction)
        
        # Sort by confidence
        results["predictions"].sort(key=lambda x: x["confidence"], reverse=True)
        
        # Get top prediction
        if results["predictions"]:
            results["top_prediction"] = results["predictions"][0]
        else:
            results["top_prediction"] = None
        
        # Save visualization if requested
        if save_result:
            self._save_visualization(image, outputs, image_path, output_dir)
        
        return results
    
    def _save_visualization(self, image, outputs, image_path, output_dir):
        """
        Save visualization of predictions
        """
        os.makedirs(output_dir, exist_ok=True)
        
        # Create visualizer
        v = Visualizer(image[:, :, ::-1], 
                      metadata=MetadataCatalog.get("rock_crystal_train"),
                      scale=1.0)
        
        # Draw predictions
        out = v.draw_instance_predictions(outputs["instances"].to("cpu"))
        
        # Save result
        filename = os.path.basename(image_path)
        output_path = os.path.join(output_dir, f"result_{filename}")
        cv2.imwrite(output_path, out.get_image()[:, :, ::-1])
        
        print(f"Result saved to: {output_path}")
    
    def classify_batch(self, image_dir, output_dir="results"):
        """
        Classify all images in a directory
        
        Args:
            image_dir: Directory containing images
            output_dir: Directory to save results
            
        Returns:
            List of classification results
        """
        results = []
        
        # Get all image files
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
        image_files = []
        
        for ext in image_extensions:
            image_files.extend([f for f in os.listdir(image_dir) if f.lower().endswith(ext)])
        
        print(f"Found {len(image_files)} images to classify")
        
        # Classify each image
        for i, image_file in enumerate(image_files):
            print(f"Processing {i+1}/{len(image_files)}: {image_file}")
            
            image_path = os.path.join(image_dir, image_file)
            try:
                result = self.classify_image(image_path, save_result=True, output_dir=output_dir)
                results.append(result)
                
                # Print top prediction
                if result["top_prediction"]:
                    pred = result["top_prediction"]
                    print(f"  Top prediction: {pred['class_name']} (confidence: {pred['confidence']:.3f})")
                else:
                    print("  No confident predictions")
                    
            except Exception as e:
                print(f"  Error processing {image_file}: {str(e)}")
        
        return results

def main():
    """
    Main function for command line usage
    """
    parser = argparse.ArgumentParser(description='Classify rock crystal images')
    parser.add_argument('--model_path', type=str, required=True, 
                       help='Path to trained model weights')
    parser.add_argument('--config_path', type=str, default=None,
                       help='Path to configuration file')
    parser.add_argument('--image_path', type=str, default=None,
                       help='Path to single image to classify')
    parser.add_argument('--image_dir', type=str, default=None,
                       help='Directory containing images to classify')
    parser.add_argument('--output_dir', type=str, default='results',
                       help='Directory to save results')
    parser.add_argument('--confidence_threshold', type=float, default=0.01,
                       help='Minimum confidence threshold')
    
    args = parser.parse_args()
    
    # Initialize classifier
    classifier = RockCrystalClassifier(
        model_path=args.model_path,
        config_path=args.config_path,
        confidence_threshold=args.confidence_threshold
    )
    
    # Classify images
    if args.image_path:
        # Single image
        result = classifier.classify_image(args.image_path, save_result=True, output_dir=args.output_dir)
        
        print("\nClassification Result:")
        print(f"Image: {result['image_path']}")
        if result['top_prediction']:
            pred = result['top_prediction']
            print(f"Predicted class: {pred['class_name']}")
            print(f"Confidence: {pred['confidence']:.3f}")
        else:
            print("No confident predictions")
    
    elif args.image_dir:
        # Batch classification
        results = classifier.classify_batch(args.image_dir, output_dir=args.output_dir)
        
        print(f"\nBatch classification completed!")
        print(f"Processed {len(results)} images")
        print(f"Results saved to: {args.output_dir}")
    
    else:
        print("Please provide either --image_path or --image_dir")

if __name__ == "__main__":
    main() 