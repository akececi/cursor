import os
import argparse
import numpy as np
from tqdm import tqdm
from detectron2.engine import DefaultPredictor
from detectron2.config import get_cfg
from detectron2 import model_zoo
from sklearn.metrics import confusion_matrix, classification_report

# Class mapping (update if your classes change)
CLASS_NAMES = ["class_01", "class_3", "class_4", "class_7", "class_8"]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', type=str, required=True)
    parser.add_argument('--test_dir', type=str, default='TEST_DATA')
    parser.add_argument('--config_path', type=str, default=None)
    parser.add_argument('--confidence_threshold', type=float, default=0.5)
    args = parser.parse_args()

    # Setup Detectron2 predictor
    cfg = get_cfg()
    if args.config_path and os.path.exists(args.config_path):
        cfg.merge_from_file(args.config_path)
    else:
        cfg.merge_from_file(model_zoo.get_config_file("COCO-Detection/faster_rcnn_R_50_FPN_3x.yaml"))
        cfg.MODEL.ROI_HEADS.NUM_CLASSES = 5
    cfg.MODEL.WEIGHTS = args.model_path
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = args.confidence_threshold
    predictor = DefaultPredictor(cfg)

    y_true = []
    y_pred = []

    # Map test folder names to class indices
    folder_to_idx = {
        "0": 0,  # TEST_DATA/0 is class 0 (corresponds to DATA/01)
        "1": 1,  # TEST_DATA/1 is class 1 (corresponds to DATA/3)
        "2": 2,  # TEST_DATA/2 is class 2 (corresponds to DATA/4)
        "3": 3,  # TEST_DATA/3 is class 3 (corresponds to DATA/7)
        "4": 4   # TEST_DATA/4 is class 4 (corresponds to DATA/8)
    }

    # Gather all test images
    test_images = []
    for class_folder in os.listdir(args.test_dir):
        folder_path = os.path.join(args.test_dir, class_folder)
        if not os.path.isdir(folder_path):
            continue
        for fname in os.listdir(folder_path):
            if fname.lower().endswith(('.jpg', '.jpeg', '.png')):
                test_images.append(os.path.join(folder_path, fname))

    print(f"Found {len(test_images)} test images.")

    for img_path in tqdm(test_images):
        # True label from folder name
        class_folder = os.path.basename(os.path.dirname(img_path))
        true_idx = folder_to_idx.get(class_folder)
        if true_idx is None:
            continue

        # Predict
        import cv2
        image = cv2.imread(img_path)
        outputs = predictor(image)
        instances = outputs["instances"].to("cpu")
        if len(instances) > 0:
            pred_idx = int(instances.pred_classes[0])
        else:
            pred_idx = -1  # No prediction

        y_true.append(true_idx)
        y_pred.append(pred_idx)

    # Remove cases where there was no prediction
    y_true_filtered = []
    y_pred_filtered = []
    for t, p in zip(y_true, y_pred):
        if p != -1:
            y_true_filtered.append(t)
            y_pred_filtered.append(p)

    labels = list(range(len(CLASS_NAMES)))
    # Confusion matrix
    cm = confusion_matrix(y_true_filtered, y_pred_filtered, labels=labels)
    print("Confusion Matrix:")
    print(cm)

    # Classification report (includes sensitivity/recall)
    print("\nClassification Report (includes sensitivity/recall):")
    print(classification_report(
        y_true_filtered, y_pred_filtered,
        labels=labels, target_names=CLASS_NAMES, digits=3, zero_division=0
    ))

    # Specificity calculation
    print("\nSpecificity for each class:")
    for i, class_name in enumerate(CLASS_NAMES):
        tn = cm.sum() - (cm[i, :].sum() + cm[:, i].sum() - cm[i, i])
        fp = cm[:, i].sum() - cm[i, i]
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        print(f"{class_name}: {specificity:.3f}")

if __name__ == "__main__":
    main()