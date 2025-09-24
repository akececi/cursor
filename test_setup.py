#!/usr/bin/env python3
"""
Test script to verify Detectron2 setup and dataset conversion
"""

import os
import sys
import json
import cv2
import numpy as np

def test_imports():
    """Test if all required modules can be imported"""
    print("Testing imports...")
    
    try:
        import torch
        print(f"✓ PyTorch {torch.__version__}")
    except ImportError as e:
        print(f"✗ PyTorch import failed: {e}")
        return False
    
    try:
        import detectron2
        print(f"✓ Detectron2 {detectron2.__version__}")
    except ImportError as e:
        print(f"✗ Detectron2 import failed: {e}")
        return False
    
    try:
        import cv2
        print(f"✓ OpenCV {cv2.__version__}")
    except ImportError as e:
        print(f"✗ OpenCV import failed: {e}")
        return False
    
    try:
        import numpy as np
        print(f"✓ NumPy {np.__version__}")
    except ImportError as e:
        print(f"✗ NumPy import failed: {e}")
        return False
    
    return True

def test_cuda():
    """Test CUDA availability"""
    print("\nTesting CUDA...")
    
    try:
        import torch
        if torch.cuda.is_available():
            print(f"✓ CUDA available: {torch.cuda.get_device_name(0)}")
            print(f"✓ CUDA version: {torch.version.cuda}")
            return True
        else:
            print("⚠ CUDA not available, will use CPU (slower)")
            return True
    except Exception as e:
        print(f"✗ CUDA test failed: {e}")
        return False

def test_dataset_structure():
    """Test if dataset folders exist and contain images"""
    print("\nTesting dataset structure...")
    
    # Check DATA folder
    if not os.path.exists("DATA"):
        print("✗ DATA folder not found")
        return False
    
    print("✓ DATA folder found")
    
    # Check class folders
    expected_classes = ['01', '3', '4', '7', '8']
    found_classes = []
    
    for class_folder in os.listdir("DATA"):
        class_path = os.path.join("DATA", class_folder)
        if os.path.isdir(class_path):
            # Count images
            image_files = [f for f in os.listdir(class_path) 
                          if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
            if image_files:
                found_classes.append(class_folder)
                print(f"✓ Class {class_folder}: {len(image_files)} images")
            else:
                print(f"⚠ Class {class_folder}: no images found")
    
    # Check if all expected classes are found
    missing_classes = set(expected_classes) - set(found_classes)
    if missing_classes:
        print(f"⚠ Missing classes: {missing_classes}")
    
    # Check TEST_DATA folder
    if os.path.exists("TEST_DATA"):
        print("✓ TEST_DATA folder found")
        test_classes = [f for f in os.listdir("TEST_DATA") 
                       if os.path.isdir(os.path.join("TEST_DATA", f))]
        print(f"✓ Test classes: {test_classes}")
    else:
        print("⚠ TEST_DATA folder not found")
    
    return len(found_classes) > 0

def test_coco_conversion():
    """Test COCO format conversion"""
    print("\nTesting COCO conversion...")
    
    try:
        # Import conversion function
        from convert_to_coco import convert_dataset_to_coco
        
        # Test conversion
        convert_dataset_to_coco("DATA", "test_coco.json", "train")
        
        # Check if file was created
        if os.path.exists("test_coco.json"):
            print("✓ COCO conversion successful")
            
            # Load and validate JSON
            with open("test_coco.json", 'r') as f:
                coco_data = json.load(f)
            
            print(f"✓ COCO file contains:")
            print(f"  - {len(coco_data['images'])} images")
            print(f"  - {len(coco_data['annotations'])} annotations")
            print(f"  - {len(coco_data['categories'])} categories")
            
            # Clean up test file
            os.remove("test_coco.json")
            return True
        else:
            print("✗ COCO file not created")
            return False
            
    except Exception as e:
        print(f"✗ COCO conversion failed: {e}")
        return False

def test_detectron2_setup():
    """Test Detectron2 configuration"""
    print("\nTesting Detectron2 setup...")
    
    try:
        from configs.rock_crystal_config import get_rock_crystal_config
        from dataset import setup_datasets
        
        # Test configuration
        cfg = get_rock_crystal_config()
        print("✓ Configuration loaded successfully")
        print(f"  - Number of classes: {cfg.MODEL.ROI_HEADS.NUM_CLASSES}")
        print(f"  - Batch size: {cfg.SOLVER.IMS_PER_BATCH}")
        print(f"  - Learning rate: {cfg.SOLVER.BASE_LR}")
        
        # Test dataset setup (this will fail if COCO files don't exist, which is expected)
        try:
            setup_datasets()
            print("✓ Dataset setup successful")
        except FileNotFoundError:
            print("⚠ Dataset setup failed (expected - run convert_to_coco.py first)")
        
        return True
        
    except Exception as e:
        print(f"✗ Detectron2 setup failed: {e}")
        return False

def main():
    """Main test function"""
    print("=" * 60)
    print("Rock Crystal Classification - Setup Test")
    print("=" * 60)
    
    tests = [
        ("Imports", test_imports),
        ("CUDA", test_cuda),
        ("Dataset Structure", test_dataset_structure),
        ("COCO Conversion", test_coco_conversion),
        ("Detectron2 Setup", test_detectron2_setup)
    ]
    
    results = []
    
    for test_name, test_func in tests:
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"✗ {test_name} test failed with exception: {e}")
            results.append((test_name, False))
    
    # Summary
    print("\n" + "=" * 60)
    print("Test Summary")
    print("=" * 60)
    
    passed = 0
    total = len(results)
    
    for test_name, result in results:
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"{test_name}: {status}")
        if result:
            passed += 1
    
    print(f"\nOverall: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n🎉 All tests passed! You're ready to start training.")
        print("\nNext steps:")
        print("1. python convert_to_coco.py")
        print("2. python train.py")
    else:
        print("\n⚠ Some tests failed. Please fix the issues before proceeding.")
        
        if not any(name == "COCO Conversion" and result for name, result in results):
            print("\nTo fix COCO conversion:")
            print("1. Ensure your dataset is properly organized")
            print("2. Run: python convert_to_coco.py")
        
        if not any(name == "Imports" and result for name, result in results):
            print("\nTo fix import issues:")
            print("1. Install missing dependencies")
            print("2. Follow the installation instructions in README.md")

if __name__ == "__main__":
    main() 