import os
import random
import shutil
from pathlib import Path

base_path = Path("data/raw/large_license_plate")
output_path = Path("data/subsampled_large_license_plate")
for split in ['train', 'val']:
    (output_path / split / 'images').mkdir(parents=True, exist_ok=True)
    (output_path / split / 'labels').mkdir(parents=True, exist_ok=True)

# Count total images
total_train = len(list((base_path / 'images' / 'train').glob('*.jpg')))
total_val = len(list((base_path / 'images' / 'val').glob('*.jpg')))
total_images = total_train + total_val
print(f"Total images: {total_images} (train: {total_train}, val: {total_val})")

# Subsample to ~800 train, ~200 val (adjust if totals are less)
train_target = min(800, total_train)
val_target = min(200, total_val)
if total_images > 1000:
    train_ratio = train_target / total_train
    val_ratio = val_target / total_val
else:
    train_ratio = 1.0
    val_ratio = 1.0

# Subsample train
train_imgs = list((base_path / 'images' / 'train').glob('*.jpg'))
selected_train = random.sample(train_imgs, int(len(train_imgs) * train_ratio))
for img in selected_train:
    shutil.copy2(img, output_path / 'train' / 'images' / img.name)
    label = base_path / 'labels' / 'train' / img.with_suffix('.txt').name
    if label.exists():
        shutil.copy2(label, output_path / 'train' / 'labels' / label.name)

# Subsample val
val_imgs = list((base_path / 'images' / 'val').glob('*.jpg'))
selected_val = random.sample(val_imgs, int(len(val_imgs) * val_ratio))
for img in selected_val:
    shutil.copy2(img, output_path / 'val' / 'images' / img.name)
    label = base_path / 'labels' / 'val' / img.with_suffix('.txt').name
    if label.exists():
        shutil.copy2(label, output_path / 'val' / 'labels' / label.name)

print(f"Subsampled: {len(selected_train)} train, {len(selected_val)} val images.")

# Update dataset.yaml if subsampling
if total_images > 1000:
    with open('data/dataset.yaml', 'w') as f:
        f.write(f"""path: ./data/subsampled_large_license_plate
train: train/images
val: val/images
nc: 1
names: ['license_plate']""")