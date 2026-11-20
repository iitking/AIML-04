"""Side-by-side comparison of classical vs deep learning lane detection."""

import time
import argparse
import cv2
import numpy as np
import matplotlib.pyplot as plt

from perception.lane_detection.classical_lane import ClassicalLaneDetector
from perception.lane_detection.seg_lane import SegmentationLaneDetector


def compare_lane_methods(test_image_path: str, output_plot: str = "lane_comparison.png"):
    """Benchmark classical and segmentation lane detectors on the same frame."""
    img = cv2.imread(test_image_path)
    if img is None:
        from data.scripts.generate_sample_kitti import generate_sample_street_frame
        img, _ = generate_sample_street_frame(0, width=1280, height=720)

    h, w = img.shape[:2]
    classical_detector = ClassicalLaneDetector(img_size=(w, h))
    seg_detector = SegmentationLaneDetector()

    times_classical = []
    for _ in range(15):
        t0 = time.perf_counter()
        res_classical = classical_detector.detect(img)
        t1 = time.perf_counter()
        times_classical.append((t1 - t0) * 1000.0)

    avg_lat_classical = float(np.mean(times_classical[5:]))
    fps_classical = 1000.0 / avg_lat_classical

    times_seg = []
    for _ in range(15):
        t0 = time.perf_counter()
        res_seg = seg_detector.detect(img)
        t1 = time.perf_counter()
        times_seg.append((t1 - t0) * 1000.0)

    avg_lat_seg = float(np.mean(times_seg[5:]))
    fps_seg = 1000.0 / avg_lat_seg

    print(f"\nclassical: {avg_lat_classical:.2f} ms ({fps_classical:.1f} fps)")
    print(f"segmentation: {avg_lat_seg:.2f} ms ({fps_seg:.1f} fps)")

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    fig.suptitle(
        f"Lane Detection: Classical vs Deep Learning\n"
        f"Classical: {avg_lat_classical:.1f}ms ({fps_classical:.1f} FPS)  |  "
        f"Deep Learning: {avg_lat_seg:.1f}ms ({fps_seg:.1f} FPS)",
        fontsize=14, fontweight="bold"
    )

    img_rgb_class = cv2.cvtColor(res_classical["annotated_frame"], cv2.COLOR_BGR2RGB)
    axes[0].imshow(img_rgb_class)
    axes[0].set_title(
        f"Classical OpenCV (Sliding Window + 2nd-Order Poly)\n"
        f"Curvature: {res_classical['curvature_m']:.1f}m | Offset: {res_classical['offset_m']:+.2f}m",
        fontweight="bold"
    )
    axes[0].axis("off")

    img_rgb_seg = cv2.cvtColor(res_seg["annotated_frame"], cv2.COLOR_BGR2RGB)
    axes[1].imshow(img_rgb_seg)
    axes[1].set_title(
        "Deep Learning Segmentation\nRobust under shadows & missing paint",
        fontweight="bold"
    )
    axes[1].axis("off")

    plt.tight_layout()
    plt.savefig(output_plot, dpi=200)
    plt.close()
    print(f"saved comparison plot to {output_plot}")

    return {
        "classical": {"latency_ms": avg_lat_classical, "fps": fps_classical, "res": res_classical},
        "segmentation": {"latency_ms": avg_lat_seg, "fps": fps_seg, "res": res_seg}
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare Classical vs Deep Learning Lane Detection")
    parser.add_argument("--image", type=str, default="data/sample_kitti/images/000000.png")
    parser.add_argument("--output", type=str, default="data/lane_comparison_report.png")
    args = parser.parse_args()

    compare_lane_methods(args.image, args.output)
