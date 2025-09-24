"""
Setup Verification Script for Crystal Image Classification System
Checks dependencies, data structure, and system requirements
"""

import os
import sys
import subprocess
from pathlib import Path

def check_python_version():
    """Check if Python version is compatible"""
    print("Checking Python version...")
    version = sys.version_info
    if version.major == 3 and version.minor >= 8:
        print(f"✅ Python {version.major}.{version.minor}.{version.micro} is compatible")
        return True
    else:
        print(f"❌ Python {version.major}.{version.minor}.{version.micro} is not compatible. Need Python 3.8+")
        return False

def check_dependencies():
    """Check if required dependencies are installed"""
    print("\nChecking dependencies...")
    
    required_packages = [
        'torch', 'torchvision', 'timm', 'opencv-python', 'albumentations',
        'numpy', 'pandas', 'scikit-learn', 'matplotlib', 'seaborn',
        'Pillow', 'tqdm'
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            if package == 'opencv-python':
                import cv2
                print(f"✅ OpenCV-Python: {cv2.__version__}")
            elif package == 'Pillow':
                import PIL
                print(f"✅ Pillow: {PIL.__version__}")
            elif package == 'scikit-learn':
                import sklearn
                print(f"✅ scikit-learn: {sklearn.__version__}")
            else:
                module = __import__(package)
                if hasattr(module, '__version__'):
                    print(f"✅ {package}: {module.__version__}")
                else:
                    print(f"✅ {package}: Installed")
        except ImportError:
            print(f"❌ {package}: Not installed")
            missing_packages.append(package)
    
    if missing_packages:
        print(f"\nMissing packages: {', '.join(missing_packages)}")
        print("Install with: pip install -r crystal_requirements.txt")
        return False
    else:
        print("\n✅ All dependencies are installed!")
        return True

def check_gpu_availability():
    """Check GPU availability and CUDA support"""
    print("\nChecking GPU availability...")
    
    try:
        import torch
        if torch.cuda.is_available():
            gpu_count = torch.cuda.device_count()
            gpu_name = torch.cuda.get_device_name(0)
            memory = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            print(f"✅ CUDA available: {torch.version.cuda}")
            print(f"✅ GPU Count: {gpu_count}")
            print(f"✅ GPU Name: {gpu_name}")
            print(f"✅ GPU Memory: {memory:.1f} GB")
            return True
        else:
            print("⚠️  CUDA not available. Training will use CPU (slower)")
            return False
    except ImportError:
        print("❌ PyTorch not installed")
        return False

def check_data_structure():
    """Check if data directories exist and have the correct structure"""
    print("\nChecking data structure...")
    
    # Check main directories
    data_dir = Path("DATA")
    test_data_dir = Path("TEST_DATA")
    
    if not data_dir.exists():
        print("❌ DATA directory not found")
        return False
    else:
        print("✅ DATA directory found")
    
    if not test_data_dir.exists():
        print("❌ TEST_DATA directory not found")
        return False
    else:
        print("✅ TEST_DATA directory found")
    
    # Check class directories in DATA
    expected_data_classes = ['01', '3', '4', '7', '8']
    for class_dir in expected_data_classes:
        class_path = data_dir / class_dir
        if class_path.exists():
            image_count = len(list(class_path.glob("*.jpg")) + list(class_path.glob("*.jpeg")) + list(class_path.glob("*.png")))
            print(f"✅ DATA/{class_dir}: {image_count} images")
        else:
            print(f"❌ DATA/{class_dir} not found")
            return False
    
    # Check class directories in TEST_DATA
    expected_test_classes = ['0', '1', '2', '3', '4']
    for class_dir in expected_test_classes:
        class_path = test_data_dir / class_dir
        if class_path.exists():
            image_count = len(list(class_path.glob("*.jpg")) + list(class_path.glob("*.jpeg")) + list(class_path.glob("*.png")))
            print(f"✅ TEST_DATA/{class_dir}: {image_count} images")
        else:
            print(f"❌ TEST_DATA/{class_dir} not found")
            return False
    
    return True

def check_disk_space():
    """Check available disk space"""
    print("\nChecking disk space...")
    
    try:
        import shutil
        total, used, free = shutil.disk_usage(".")
        
        free_gb = free / (1024**3)
        total_gb = total / (1024**3)
        
        print(f"✅ Total disk space: {total_gb:.1f} GB")
        print(f"✅ Free disk space: {free_gb:.1f} GB")
        
        if free_gb < 5:
            print("⚠️  Low disk space. Consider freeing up space before training.")
            return False
        else:
            print("✅ Sufficient disk space available")
            return True
            
    except Exception as e:
        print(f"❌ Could not check disk space: {e}")
        return False

def check_memory():
    """Check system memory"""
    print("\nChecking system memory...")
    
    try:
        import psutil
        memory = psutil.virtual_memory()
        memory_gb = memory.total / (1024**3)
        available_gb = memory.available / (1024**3)
        
        print(f"✅ Total RAM: {memory_gb:.1f} GB")
        print(f"✅ Available RAM: {available_gb:.1f} GB")
        
        if available_gb < 4:
            print("⚠️  Low available memory. Consider closing other applications.")
            return False
        else:
            print("✅ Sufficient memory available")
            return True
            
    except ImportError:
        print("⚠️  psutil not installed, cannot check memory")
        return True
    except Exception as e:
        print(f"❌ Could not check memory: {e}")
        return False

def create_test_sample():
    """Create a minimal test to verify the system works"""
    print("\nCreating test sample...")
    
    try:
        # Import main components
        import torch
        import torchvision.transforms as transforms
        import albumentations as A
        from albumentations.pytorch import ToTensorV2
        
        # Test basic functionality
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"✅ Device set to: {device}")
        
        # Test albumentations
        transform = A.Compose([
            A.Resize(224, 224),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ])
        print("✅ Data transformations working")
        
        return True
        
    except Exception as e:
        print(f"❌ Test failed: {e}")
        return False

def main():
    """Run all verification checks"""
    print("="*60)
    print("CRYSTAL IMAGE CLASSIFICATION SYSTEM SETUP VERIFICATION")
    print("="*60)
    
    checks = [
        ("Python Version", check_python_version),
        ("Dependencies", check_dependencies),
        ("GPU Availability", check_gpu_availability),
        ("Data Structure", check_data_structure),
        ("Disk Space", check_disk_space),
        ("System Memory", check_memory),
        ("Test Sample", create_test_sample)
    ]
    
    results = {}
    
    for check_name, check_func in checks:
        try:
            results[check_name] = check_func()
        except Exception as e:
            print(f"❌ {check_name} check failed with error: {e}")
            results[check_name] = False
    
    # Summary
    print("\n" + "="*60)
    print("VERIFICATION SUMMARY")
    print("="*60)
    
    all_passed = True
    for check_name, passed in results.items():
        status = "✅ PASS" if passed else "❌ FAIL"
        print(f"{check_name:20}: {status}")
        if not passed:
            all_passed = False
    
    print("="*60)
    
    if all_passed:
        print("🎉 All checks passed! System is ready for crystal classification.")
        print("\nNext steps:")
        print("1. Run: python new_.py")
        print("2. Or customize settings in config.py first")
    else:
        print("⚠️  Some checks failed. Please address the issues above before proceeding.")
        print("\nCommon solutions:")
        print("1. Install missing dependencies: pip install -r crystal_requirements.txt")
        print("2. Ensure DATA and TEST_DATA directories are properly structured")
        print("3. Free up disk space if needed")
    
    return all_passed

if __name__ == "__main__":
    main() 