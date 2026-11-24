import os
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw


def generate_sample_crop_dataset(output_dir: Path):
    """
    Generates a minimal structured sample dataset with 3 classes
    (Tomato___Early_blight, Tomato___healthy, Potato___Early_blight)
    to verify and test the ML training and evaluation scripts locally.
    """
    print(f"Generating sample test dataset in '{output_dir}'...")
    output_dir.mkdir(parents=True, exist_ok=True)

    classes = {
        "Tomato___Early_blight": {"leaf_color": (34, 139, 34), "lesion_color": (101, 67, 33)},
        "Tomato___healthy": {"leaf_color": (46, 139, 87), "lesion_color": None},
        "Potato___Early_blight": {"leaf_color": (40, 110, 40), "lesion_color": (90, 50, 20)},
    }

    for class_name, palette in classes.items():
        c_dir = output_dir / class_name
        c_dir.mkdir(parents=True, exist_ok=True)

        for i in range(25):
            # Create synthetic leaf background
            img = Image.new("RGB", (256, 256), color=(220, 220, 220))
            draw = ImageDraw.Draw(img)

            # Draw leaf ellipse
            draw.ellipse([30, 20, 226, 236], fill=palette["leaf_color"], outline=(20, 80, 20))

            # Draw concentric blight spots if diseased
            if palette["lesion_color"]:
                for _ in range(4):
                    cx = np.random.randint(70, 180)
                    cy = np.random.randint(60, 180)
                    r = np.random.randint(15, 28)
                    # Concentric rings
                    draw.ellipse([cx - r - 4, cy - r - 4, cx + r + 4, cy + r + 4], fill=(180, 180, 0))
                    draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=palette["lesion_color"])
                    draw.ellipse([cx - r // 2, cy - r // 2, cx + r // 2, cy + r // 2], fill=(40, 20, 10))

            file_path = c_dir / f"sample_leaf_{i+1:02d}.jpg"
            img.save(file_path, "JPEG")

    print("Sample dataset successfully created!")
    print(f"Total classes: {len(classes)} | Images per class: 15")
    print(f"Path: {output_dir.resolve()}")


if __name__ == "__main__":
    target = Path(__file__).resolve().parent.parent / "ml" / "data" / "raw"
    generate_sample_crop_dataset(target)
