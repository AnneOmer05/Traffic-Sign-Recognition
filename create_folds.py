from pathlib import Path
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

# Change this to your dataset root folder
DATASET_DIR = Path("../Training Set")

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

records = []

for image_path in DATASET_DIR.rglob("*"):
    if not image_path.is_file():
        continue

    if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
        continue

    # Expected filename: class_package_image.jpg
    parts = image_path.stem.split("_")

    if len(parts) != 3:
        print(f"Skipping unexpected filename: {image_path.name}")
        continue

    class_id, package_id, image_id = map(int, parts)

    records.append(
        {
            "image_path": str(image_path),
            "label": class_id,
            "package_id": package_id,
            "group": f"{class_id}_{package_id}",
        }
    )

df = pd.DataFrame(records)

if df.empty:
    raise ValueError("No valid images found. Check DATASET_DIR.")

# Verify that every package contains 30 images
package_sizes = df.groupby("group").size()
print("Package image counts:")
print(package_sizes.value_counts().sort_index())

if not (package_sizes == 30).all():
    print("Warning: Some packages do not contain exactly 30 images.")

# Each class must have at least 5 distinct packages
packages_per_class = df.groupby("label")["group"].nunique()
print("\nPackages per class:")
print(packages_per_class)

if (packages_per_class < 5).any():
    raise ValueError("Each class needs at least 5 packages for 5-fold CV.")

# Create 5 folds without splitting any package
skf = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42,
)

df["fold"] = -1

for fold, (_, val_idx) in enumerate(skf.split(df, y=df["label"], groups=df["group"])):
    df.loc[val_idx, "fold"] = fold

# Save the split manifest
df.to_csv("traffic_sign_folds.csv", index=False)

print("\nImages:", len(df))
print("Packages:", df["group"].nunique())
print("\nImages per fold:")
print(df.groupby("fold").size())

print("\nPackages per class and fold:")
print(
    df.drop_duplicates(["group", "fold"]).pivot_table(
        index="label",
        columns="fold",
        values="group",
        aggfunc="count",
        fill_value=0,
    )
)

print("\nSaved: traffic_sign_folds.csv")
