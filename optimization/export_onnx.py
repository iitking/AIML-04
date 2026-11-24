"""Export PyTorch YOLO model to ONNX format."""

import os
import argparse
import onnx
from ultralytics import YOLO


def export_yolo_to_onnx(
    weights_path: str = "yolov8n.pt",
    output_dir: str = "optimization/models",
    img_size: int = 640,
    half_precision: bool = False,
    dynamic: bool = False
) -> str:
    """Export a YOLO model to ONNX and validate the output."""
    os.makedirs(output_dir, exist_ok=True)
    os.environ["YOLO_CONFIG_DIR"] = "/tmp/ultralytics"

    print(f"[onnx] loading {weights_path}")
    model = YOLO(weights_path)

    print(f"[onnx] exporting (imgsz={img_size}, half={half_precision}, dynamic={dynamic})")
    onnx_path = model.export(
        format="onnx",
        imgsz=img_size,
        half=half_precision,
        dynamic=dynamic,
        simplify=True
    )

    print(f"[onnx] validating model at {onnx_path}")
    onnx_model = onnx.load(onnx_path)
    onnx.checker.check_model(onnx_model)
    print(f"[onnx] check passed, opset {onnx_model.opset_import[0].version}")

    target_path = os.path.join(output_dir, "yolo_detector.onnx")
    import shutil
    shutil.copy2(onnx_path, target_path)
    print(f"exported to {target_path}")

    return target_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export YOLO to ONNX")
    parser.add_argument("--weights", type=str, default="yolov8n.pt")
    parser.add_argument("--outdir", type=str, default="optimization/models")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--half", action="store_true", help="FP16 half precision")
    args = parser.parse_args()

    export_yolo_to_onnx(
        weights_path=args.weights,
        output_dir=args.outdir,
        img_size=args.imgsz,
        half_precision=args.half
    )
