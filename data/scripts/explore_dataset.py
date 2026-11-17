"""KITTI / BDD100k dataset exploration and class balance analysis."""

import os
import glob
import json
import argparse
from typing import Dict, List, Tuple
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

KITTI_CLASSES = [
    "Car", "Van", "Truck", "Pedestrian", "Person_sitting",
    "Cyclist", "Tram", "Misc", "DontCare"
]

TARGET_MAPPING = {
    "Car": "car",
    "Van": "car",
    "Truck": "truck",
    "Tram": "truck",
    "Pedestrian": "pedestrian",
    "Person_sitting": "pedestrian",
    "Cyclist": "cyclist"
}


class KittiDatasetExplorer:
    def __init__(self, data_dir: str):
        self.data_dir = data_dir
        self.label_dir = os.path.join(data_dir, "labels")
        self.image_dir = os.path.join(data_dir, "images")
        self.records: List[Dict] = []
        self.df: pd.DataFrame = pd.DataFrame()

    def parse_labels(self) -> pd.DataFrame:
        """Parse all KITTI annotation files into a dataframe."""
        label_files = glob.glob(os.path.join(self.label_dir, "*.txt"))
        if not label_files:
            print(f"no label files found in {self.label_dir}")
            return pd.DataFrame()

        records = []
        for file_path in label_files:
            img_id = os.path.splitext(os.path.basename(file_path))[0]
            with open(file_path, "r") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) < 15:
                        continue
                    obj_type = parts[0]
                    truncated = float(parts[1])
                    occluded = int(parts[2])
                    alpha = float(parts[3])
                    bbox = [float(p) for p in parts[4:8]]
                    dims = [float(p) for p in parts[8:11]]
                    loc = [float(p) for p in parts[11:14]]
                    rot_y = float(parts[14])

                    width = max(0.0, bbox[2] - bbox[0])
                    height = max(0.0, bbox[3] - bbox[1])
                    aspect_ratio = width / (height + 1e-6)
                    area = width * height

                    target_cls = TARGET_MAPPING.get(obj_type, "ignore")

                    records.append({
                        "image_id": img_id,
                        "raw_class": obj_type,
                        "target_class": target_cls,
                        "truncated": truncated,
                        "occluded": occluded,
                        "alpha": alpha,
                        "xmin": bbox[0],
                        "ymin": bbox[1],
                        "xmax": bbox[2],
                        "ymax": bbox[3],
                        "width": width,
                        "height": height,
                        "aspect_ratio": aspect_ratio,
                        "area": area,
                        "center_x": bbox[0] + width / 2.0,
                        "center_y": bbox[1] + height / 2.0,
                        "dim_h": dims[0],
                        "dim_w": dims[1],
                        "dim_l": dims[2],
                        "loc_x": loc[0],
                        "loc_y": loc[1],
                        "loc_z": loc[2],
                        "rot_y": rot_y
                    })

        self.df = pd.DataFrame(records)
        print(f"parsed {len(self.df)} annotations across {len(label_files)} frames")
        return self.df

    def compute_class_balance(self) -> Dict[str, any]:
        """Calculate class frequencies and imbalance ratio."""
        if self.df.empty:
            return {}

        raw_counts = self.df["raw_class"].value_counts().to_dict()
        target_counts = self.df[self.df["target_class"] != "ignore"]["target_class"].value_counts().to_dict()

        total_valid = sum(target_counts.values())
        percentages = {k: (v / total_valid) * 100.0 for k, v in target_counts.items()}

        max_c = max(target_counts.values()) if target_counts else 1
        min_c = min(target_counts.values()) if target_counts else 1
        imbalance_ratio = max_c / max(1, min_c)

        return {
            "total_objects": len(self.df),
            "valid_target_objects": total_valid,
            "raw_class_counts": raw_counts,
            "target_class_counts": target_counts,
            "target_class_percentages": percentages,
            "imbalance_ratio": float(imbalance_ratio)
        }

    def plot_eda_dashboard(self, output_path: str = "eda_kitti_report.png"):
        """Generate a 4-panel EDA visualization."""
        if self.df.empty:
            print("dataframe is empty, skipping plot")
            return

        valid_df = self.df[self.df["target_class"] != "ignore"]
        sns.set_theme(style="whitegrid", palette="muted")
        fig, axes = plt.subplots(2, 2, figsize=(15, 11))
        fig.suptitle("KITTI Vision Benchmark — Dataset Exploratory Analysis",
                     fontsize=15, fontweight="bold")

        counts = valid_df["target_class"].value_counts()
        sns.barplot(x=counts.index, y=counts.values, ax=axes[0, 0], palette="viridis")
        axes[0, 0].set_title("Target Class Distribution & Balance", fontweight="bold")
        axes[0, 0].set_xlabel("Object Class")
        axes[0, 0].set_ylabel("Count")
        for i, val in enumerate(counts.values):
            axes[0, 0].text(i, val + max(counts.values)*0.02, f"{val} ({val/len(valid_df)*100:.1f}%)",
                            ha='center', fontweight='semibold')

        sns.boxplot(x="target_class", y="area", data=valid_df, ax=axes[0, 1], palette="Set2")
        axes[0, 1].set_yscale("log")
        axes[0, 1].set_title("Object Scale Distribution (BBox Area, Log Scale)", fontweight="bold")
        axes[0, 1].set_xlabel("Class")
        axes[0, 1].set_ylabel("Area (px²)")

        sns.kdeplot(
            x=valid_df["center_x"],
            y=valid_df["center_y"],
            cmap="inferno",
            fill=True,
            thresh=0.05,
            ax=axes[1, 0]
        )
        axes[1, 0].set_title("Spatial Heatmap of Object Centers", fontweight="bold")
        axes[1, 0].set_xlabel("Image X (pixels)")
        axes[1, 0].set_ylabel("Image Y (pixels)")
        axes[1, 0].invert_yaxis()

        for cls in valid_df["target_class"].unique():
            cls_df = valid_df[valid_df["target_class"] == cls]
            sns.kdeplot(cls_df["aspect_ratio"], label=cls, ax=axes[1, 1], fill=True, alpha=0.3)
        axes[1, 1].set_xlim(0, 3.5)
        axes[1, 1].set_title("Aspect Ratio Profiles", fontweight="bold")
        axes[1, 1].set_xlabel("Aspect Ratio")
        axes[1, 1].set_ylabel("Density")
        axes[1, 1].legend()

        plt.tight_layout()
        os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)
        plt.savefig(output_path, dpi=200)
        plt.close()
        print(f"saved EDA dashboard to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="KITTI/BDD100k EDA & Class Balance Analysis")
    parser.add_argument("--data_dir", type=str, default="data/sample_kitti")
    parser.add_argument("--output_plot", type=str, default="data/kitti_eda_report.png")
    args = parser.parse_args()

    explorer = KittiDatasetExplorer(args.data_dir)
    explorer.parse_labels()
    stats = explorer.compute_class_balance()
    print("\n--- class balance report ---")
    print(json.dumps(stats, indent=2))
    explorer.plot_eda_dashboard(args.output_plot)


if __name__ == "__main__":
    main()
