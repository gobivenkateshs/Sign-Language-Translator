"""
check_dataset.py
----------------
Quick audit of the dataset folder.
Usage:
    python check_dataset.py
"""
import os

DATASET_DIR = "dataset"
CLASSES = ["hello", "yes", "no", "thankyou", "please"]
TARGET = 300

print("\n=== Dataset Audit ===\n")
total = 0
for cls in CLASSES:
    folder = os.path.join(DATASET_DIR, cls)
    if not os.path.isdir(folder):
        print(f"  {cls:10s}: MISSING folder")
        continue
    count = len([f for f in os.listdir(folder) if f.lower().endswith(".jpg")])
    bar = "█" * (count * 20 // TARGET) + "░" * (20 - count * 20 // TARGET)
    status = "✓" if count >= TARGET else "✗"
    print(f"  {status} {cls:10s}: {count:4d}/{TARGET}  [{bar}]")
    total += count

print(f"\n  Total images: {total}\n")
