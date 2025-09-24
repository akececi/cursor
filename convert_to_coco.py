import os
import json
import cv2
import numpy as np
from pathlib import Path
import argparse
from tqdm import tqdm

def convert_dataset_to_coco(data_dir, output_file, split='train'):
    """
    Convert rock crystal dataset to COCO format
    
    Args:
        data_dir: Path to the data directory containing class folders
        output_file: Path to save the COCO JSON file
        split: 'train' or 'val' to indicate dataset split
    """
    
    # COCO format structure
    coco_format = {
        "info": {
            "description": "Rock Crystal Classification Dataset",
            "version": "1.0",
            "year": 2024,
            "contributor": "Rock Crystal Research",
            "url": ""
        },
        "licenses": [],
        "images": [],
        "annotations": [],
        "categories": []
    }
    
    # Define categories (classes)
    class_mapping = {
        '01': 1,
        '3': 2, 
        '4': 3,
        '7': 4,
        '8': 5
    }
    
    # Add categories to COCO format
    for class_name, class_id in class_mapping.items():
        coco_format["categories"].append({
            "id": class_id,
            "name": f"class_{class_name}",
            "supercategory": "rock_crystal"
        })
    
    annotation_id = 1
    
    # Process each class folder
    for class_folder in os.listdir(data_dir):
        class_path = os.path.join(data_dir, class_folder)
        
        if not os.path.isdir(class_path) or class_folder not in class_mapping:
            continue
            
        class_id = class_mapping[class_folder]
        
        print(f"Processing class {class_folder} (ID: {class_id})")
        
        # Process each image in the class folder
        image_files = [f for f in os.listdir(class_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        
        for img_file in tqdm(image_files, desc=f"Class {class_folder}"):
            img_path = os.path.join(class_path, img_file)
            
            # Read image to get dimensions
            img = cv2.imread(img_path)
            if img is None:
                print(f"Warning: Could not read image {img_path}")
                continue
                
            height, width = img.shape[:2]
            
            # Add image info to COCO format
            image_info = {
                "id": len(coco_format["images"]) + 1,
                "file_name": f"{class_folder}/{img_file}",
                "height": height,
                "width": width
            }
            coco_format["images"].append(image_info)
            
            # Add annotation (classification annotation)
            # For classification, we create a bounding box that covers the entire image
            annotation = {
                "id": annotation_id,
                "image_id": image_info["id"],
                "category_id": class_id,
                "bbox": [0, 0, width, height],  # Full image bounding box
                "area": width * height,
                "iscrowd": 0
            }
            coco_format["annotations"].append(annotation)
            annotation_id += 1
    
    # Save COCO format to JSON file
    with open(output_file, 'w') as f:
        json.dump(coco_format, f, indent=2)
    
    print(f"COCO format saved to {output_file}")
    print(f"Total images: {len(coco_format['images'])}")
    print(f"Total annotations: {len(coco_format['annotations'])}")
    print(f"Classes: {len(coco_format['categories'])}")

def main():
    parser = argparse.ArgumentParser(description='Convert rock crystal dataset to COCO format')
    parser.add_argument('--data_dir', type=str, default='DATA', help='Path to data directory')
    parser.add_argument('--output_dir', type=str, default='coco_dataset', help='Output directory for COCO files')
    parser.add_argument('--train_split', type=float, default=0.8, help='Train split ratio')
    
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Convert training data
    print("Converting training data to COCO format...")
    convert_dataset_to_coco(
        args.data_dir, 
        os.path.join(args.output_dir, 'train_coco.json'),
        'train'
    )
    
    # Convert test data
    if os.path.exists('TEST_DATA'):
        print("Converting test data to COCO format...")
        convert_dataset_to_coco(
            'TEST_DATA', 
            os.path.join(args.output_dir, 'test_coco.json'),
            'test'
        )

if __name__ == "__main__":
    main() 