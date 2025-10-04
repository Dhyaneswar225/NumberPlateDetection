from pathlib import Path

base_path = Path("data/raw/large_license_plate")
print(f"Train images: {len(list((base_path / 'images' / 'train').glob('*.jpg')))}")
print(f"Val images: {len(list((base_path / 'images' / 'val').glob('*.jpg')))}")
print(f"Test images: {len(list((base_path / 'images' / 'test').glob('*.jpg')))}")