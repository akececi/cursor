import os
from PIL import Image
import cv2
from tqdm import tqdm
import argparse

def verify_images(data_dir):
    """
    Iterates through all images in a directory and its subdirectories
    to check for corruption.
    """
    corrupted_files = []
    print(f"Verifying images in: {data_dir}")
    
    if not os.path.isdir(data_dir):
        print(f"Error: Directory not found at {data_dir}")
        return corrupted_files

    # Walk through all directories and subdirectories
    all_files = []
    for root, _, files in os.walk(data_dir):
        for filename in files:
            if filename.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                all_files.append(os.path.join(root, filename))

    if not all_files:
        return corrupted_files

    print(f"Found {len(all_files)} images to check in {data_dir}...")
    for filepath in tqdm(all_files, desc="Verifying..."):
        try:
            # --- Method 1: Using PIL ---
            # This is a more robust check. .verify() only checks headers.
            # .load() decodes the full image, which will fail on corruption.
            with Image.open(filepath) as img:
                img.load()
            
            # --- Method 2: Using OpenCV ---
            # A good second check for different types of corruption.
            cv_img = cv2.imread(filepath)
            if cv_img is None:
                raise ValueError("OpenCV could not read the image.")

        except Exception as e:
            # This block will now correctly catch the error.
            tqdm.write(f"\n[CORRUPTED] Found corrupted file: {filepath}")
            tqdm.write(f"  - Error: {e}")
            corrupted_files.append(filepath)

    return corrupted_files

def main():
    parser = argparse.ArgumentParser(description='Verify image files in a dataset.')
    parser.add_argument('--data_dir', type=str, default='DATA', help='Path to the main data directory.')
    parser.add_argument('--test_dir', type=str, default='TEST_DATA', help='Path to the test data directory.')
    args = parser.parse_args()

    print("--- Starting Image Verification ---")
    
    data_directories = []
    if os.path.exists(args.data_dir):
        data_directories.append(args.data_dir)
    if os.path.exists(args.test_dir):
        data_directories.append(args.test_dir)

    if not data_directories:
        print(f"Error: Could not find '{args.data_dir}' or '{args.test_dir}' directories.")
        return

    all_corrupted = []
    for directory in data_directories:
        corrupted = verify_images(directory)
        all_corrupted.extend(corrupted)
        
    print("\n--- Verification Complete ---")
    if all_corrupted:
        print(f"\nFound {len(all_corrupted)} corrupted image(s):")
        for f in all_corrupted:
            print(f" - {f}")
        print("\nPlease REMOVE or REPLACE these files from your dataset.")
        print("After cleaning the files, you MUST run 'convert_to_coco.py' again before training.")
    else:
        print("\n🎉 All images seem to be valid!")

if __name__ == "__main__":
    main() 