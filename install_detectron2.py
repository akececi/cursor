#!/usr/bin/env python3
"""
Installation script for Detectron2 and dependencies for rock crystal classification
"""

import subprocess
import sys
import os

def run_command(command, description):
    """Run a command and handle errors"""
    print(f"\n{description}...")
    print(f"Running: {command}")
    
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print("✓ Success!")
        if result.stdout:
            print(result.stdout)
        return True
    except subprocess.CalledProcessError as e:
        print(f"✗ Error: {e}")
        if e.stdout:
            print(f"stdout: {e.stdout}")
        if e.stderr:
            print(f"stderr: {e.stderr}")
        return False

def main():
    """Main installation function"""
    print("=" * 60)
    print("Detectron2 Installation for Rock Crystal Classification")
    print("=" * 60)
    
    # Check if conda is available
    if not run_command("conda --version", "Checking conda availability"):
        print("Conda not found. Please install Anaconda or Miniconda first.")
        return False
    
    # Create conda environment
    env_name = "rock_crystal_detectron2"
    if not run_command(f"conda create -n {env_name} python=3.10 -y", f"Creating conda environment '{env_name}'"):
        return False
    
    # Activate environment and install PyTorch
    print(f"\nActivating conda environment '{env_name}'...")
    print("Please run the following commands in your terminal:")
    print(f"conda activate {env_name}")
    print("conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia")
    print("pip install -r requirements.txt")
    
    # Install Detectron2
    print("\nInstalling Detectron2...")
    print("Please run the following command:")
    print("python -m pip install 'git+https://github.com/facebookresearch/detectron2.git'")
    
    # Alternative installation method
    print("\nAlternative installation method (if the above doesn't work):")
    print("git clone https://github.com/facebookresearch/detectron2.git")
    print("cd detectron2")
    print("python setup.py build develop")
    
    print("\n" + "=" * 60)
    print("Installation instructions completed!")
    print("=" * 60)
    print("\nNext steps:")
    print("1. Activate the conda environment: conda activate rock_crystal_detectron2")
    print("2. Install PyTorch: conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia")
    print("3. Install requirements: pip install -r requirements.txt")
    print("4. Install Detectron2: python -m pip install 'git+https://github.com/facebookresearch/detectron2.git'")
    print("5. Convert dataset: python convert_to_coco.py")
    print("6. Train model: python train.py")
    print("7. Test inference: python inference.py --model_path output/model_final.pth --image_path your_image.jpg")
    
    return True

if __name__ == "__main__":
    main() 