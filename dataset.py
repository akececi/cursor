import os
import json
import cv2
import numpy as np
from detectron2.structures import BoxMode
from detectron2.data import DatasetCatalog, MetadataCatalog

def get_rock_crystal_dicts(img_dir, json_file):
    """
    Load rock crystal dataset in COCO format for Detectron2
    
    Args:
        img_dir: Directory containing the images
        json_file: Path to COCO format JSON file
    
    Returns:
        List of dictionaries in Detectron2 format
    """
    with open(json_file, 'r') as f:
        coco_data = json.load(f)
    
    dataset_dicts = []
    
    # Create image ID to annotations mapping
    img_to_anns = {}
    for ann in coco_data['annotations']:
        img_id = ann['image_id']
        if img_id not in img_to_anns:
            img_to_anns[img_id] = []
        img_to_anns[img_id].append(ann)
    
    # Process each image
    for img_info in coco_data['images']:
        record = {}
        
        # Image path
        img_path = os.path.join(img_dir, img_info['file_name'])
        if not os.path.exists(img_path):
            print(f"Warning: Image not found: {img_path}")
            continue
        
        # Read image
        img = cv2.imread(img_path)
        if img is None:
            print(f"Warning: Could not read image: {img_path}")
            continue
        
        height, width = img.shape[:2]
        
        record["file_name"] = img_path
        record["height"] = height
        record["width"] = width
        record["image_id"] = img_info['id']
        
        # Get annotations for this image
        annos = img_to_anns.get(img_info['id'], [])
        objs = []
        
        for anno in annos:
            # Convert COCO bbox format [x, y, width, height] to Detectron2 format [x1, y1, x2, y2]
            bbox = anno['bbox']
            x1, y1, w, h = bbox
            x2, y2 = x1 + w, y1 + h
            
            obj = {
                "bbox": [x1, y1, x2, y2],
                "bbox_mode": BoxMode.XYXY_ABS,
                "category_id": anno['category_id'] - 1,  # Detectron2 uses 0-based indexing
                "iscrowd": anno['iscrowd']
            }
            objs.append(obj)
        
        record["annotations"] = objs
        dataset_dicts.append(record)
    
    return dataset_dicts

def register_rock_crystal_dataset(name, img_dir, json_file):
    """
    Register rock crystal dataset with Detectron2
    
    Args:
        name: Dataset name
        img_dir: Directory containing images
        json_file: Path to COCO format JSON file
    """
    DatasetCatalog.register(name, lambda: get_rock_crystal_dicts(img_dir, json_file))
    
    # Set metadata
    MetadataCatalog.get(name).set(
        thing_classes=["class_01", "class_3", "class_4", "class_7", "class_8"],
        thing_colors=[(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255)]
    )

def setup_datasets():
    """
    Setup training and test datasets
    """
    # Register training dataset
    register_rock_crystal_dataset(
        "rock_crystal_train",
        "DATA",
        "coco_dataset/train_coco.json"
    )
    
    # Register test dataset
    register_rock_crystal_dataset(
        "rock_crystal_test", 
        "TEST_DATA",
        "coco_dataset/test_coco.json"
    )
    
    print("Datasets registered successfully!")
    print("Training dataset: rock_crystal_train")
    print("Test dataset: rock_crystal_test") 