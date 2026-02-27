import os
import shutil
import random

# ====== CHANGE THIS ======
src_dir = "PlantVillage"       # folder where you extracted the zip
dst_dir = "dataset"             # folder where train/test will be created
train_ratio = 0.8               # 80% train, 20% test

# ====== DETERMINE CLASSES ======
all_folders = os.listdir(src_dir)
healthy_classes = [f for f in all_folders if f.lower().endswith("healthy")]
abnormal_classes = [f for f in all_folders if f not in healthy_classes and "background" not in f.lower()]

def copy_and_split(folders, label):
    all_images = []
    for f in folders:
        folder_path = os.path.join(src_dir, f)
        imgs = [os.path.join(folder_path, img) for img in os.listdir(folder_path)
                if img.lower().endswith(".jpg") or img.lower().endswith(".jpeg") or img.lower().endswith(".png")]
        all_images.extend(imgs)

    random.shuffle(all_images)
    split_idx = int(len(all_images) * train_ratio)
    train_images = all_images[:split_idx]
    test_images = all_images[split_idx:]

    # Create folders BEFORE copying
    train_folder = os.path.join(dst_dir, "train", label)
    test_folder = os.path.join(dst_dir, "test", label)
    os.makedirs(train_folder, exist_ok=True)
    os.makedirs(test_folder, exist_ok=True)

    # Copy images
    for img in train_images:
        dst_path = os.path.join(train_folder, os.path.basename(img))
        shutil.copy(img, dst_path)
    for img in test_images:
        dst_path = os.path.join(test_folder, os.path.basename(img))
        shutil.copy(img, dst_path)

# ====== RUN FOR BOTH CLASSES ======
copy_and_split(healthy_classes, "healthy")
copy_and_split(abnormal_classes, "abnormal")

print("✅ Dataset arranged successfully!")