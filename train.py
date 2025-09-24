import os
import sys
import torch
import detectron2
from detectron2.utils.logger import setup_logger
from detectron2.engine import DefaultTrainer
from detectron2.evaluation import COCOEvaluator
from detectron2.data import build_detection_train_loader, build_detection_test_loader
from detectron2.config import get_cfg
from detectron2 import model_zoo

# Import our custom modules
from configs.rock_crystal_config import get_rock_crystal_config
from dataset import setup_datasets

class RockCrystalTrainer(DefaultTrainer):
    """
    Custom trainer for rock crystal classification
    """
    
    @classmethod
    def build_evaluator(cls, cfg, dataset_name, output_folder=None):
        """
        Create evaluator for the dataset
        """
        if output_folder is None:
            output_folder = os.path.join(cfg.OUTPUT_DIR, "inference")
        return COCOEvaluator(dataset_name, cfg, True, output_folder)
    
    @classmethod
    def build_train_loader(cls, cfg):
        """
        Build training data loader
        """
        return build_detection_train_loader(cfg)
    
    @classmethod
    def build_test_loader(cls, cfg, dataset_name):
        """
        Build test data loader
        """
        return build_detection_test_loader(cfg, dataset_name)

def main():
    """
    Main training function
    """
    # Setup logger
    setup_logger()
    
    # Check if CUDA is available
    if torch.cuda.is_available():
        print(f"CUDA available: {torch.cuda.get_device_name(0)}")
        print(f"CUDA version: {torch.version.cuda}")
    else:
        print("CUDA not available, using CPU")
    
    # Setup datasets
    print("Setting up datasets...")
    setup_datasets()
    
    # Get configuration
    print("Loading configuration...")
    cfg = get_rock_crystal_config()
    
    # Create output directory
    os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)
    
    # Save configuration
    with open(os.path.join(cfg.OUTPUT_DIR, "config.yaml"), "w") as f:
        f.write(cfg.dump())
    
    print("Configuration:")
    print(f"  Training dataset: {cfg.DATASETS.TRAIN}")
    print(f"  Test dataset: {cfg.DATASETS.TEST}")
    print(f"  Number of classes: {cfg.MODEL.ROI_HEADS.NUM_CLASSES}")
    print(f"  Batch size: {cfg.SOLVER.IMS_PER_BATCH}")
    print(f"  Learning rate: {cfg.SOLVER.BASE_LR}")
    print(f"  Max iterations: {cfg.SOLVER.MAX_ITER}")
    print(f"  Output directory: {cfg.OUTPUT_DIR}")
    
    # Create trainer
    trainer = RockCrystalTrainer(cfg)
    
    # Start training
    print("Starting training...")
    trainer.resume_or_load(resume=False)
    trainer.train()
    
    print("Training completed!")
    print(f"Model saved to: {cfg.OUTPUT_DIR}")

if __name__ == "__main__":
    main() 