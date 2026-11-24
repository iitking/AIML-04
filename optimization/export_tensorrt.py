"""TensorRT engine builder for NVIDIA GPU environments."""

import os
import sys
import argparse
import subprocess
from typing import Optional


def build_tensorrt_engine_trtexec(
    onnx_path: str = "optimization/models/yolo_detector.onnx",
    engine_path: str = "optimization/models/yolo_detector.engine",
    fp16: bool = True,
    workspace_gb: int = 4
) -> bool:
    """Build a TensorRT engine using the trtexec CLI tool."""
    trtexec_cmd = [
        "trtexec",
        f"--onnx={onnx_path}",
        f"--saveEngine={engine_path}",
        f"--memPoolSize=workspace:{workspace_gb * 1024}MiB"
    ]
    if fp16:
        trtexec_cmd.append("--fp16")

    cmd_str = " ".join(trtexec_cmd)
    print(f"\n[trt] compiling via: {cmd_str}\n")

    try:
        res = subprocess.run(trtexec_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if res.returncode == 0:
            print(f"[trt] engine saved to {engine_path}")
            return True
        else:
            print(f"[trt] trtexec returned {res.returncode}: {res.stderr[:300]}")
            return False
    except FileNotFoundError:
        print("[trt] trtexec not found on PATH")
        return False


def build_tensorrt_engine_python(
    onnx_path: str = "optimization/models/yolo_detector.onnx",
    engine_path: str = "optimization/models/yolo_detector.engine",
    fp16: bool = True,
    workspace_gb: int = 4
) -> bool:
    """Build a TensorRT engine using the Python API."""
    try:
        import tensorrt as trt
    except ImportError:
        print("[trt] tensorrt package not installed (requires NVIDIA CUDA)")
        return False

    TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(TRT_LOGGER)
    network_flags = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    network = builder.create_network(network_flags)
    parser = trt.OnnxParser(network, TRT_LOGGER)

    with open(onnx_path, "rb") as model_file:
        if not parser.parse(model_file.read()):
            print("[trt] failed to parse ONNX model:")
            for error in range(parser.num_errors):
                print(parser.get_error(error))
            return False

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_gb * (1 << 30))

    if fp16 and builder.platform_has_fast_fp16:
        config.set_flag(trt.BuilderFlag.FP16)
        print("[trt] FP16 precision enabled")

    print("[trt] building engine (this may take 1-3 minutes)...")
    serialized_engine = builder.build_serialized_network(network, config)
    if serialized_engine is None:
        print("[trt] engine compilation failed")
        return False

    os.makedirs(os.path.dirname(engine_path), exist_ok=True)
    with open(engine_path, "wb") as f:
        f.write(serialized_engine)

    print(f"[trt] engine saved to {engine_path}")
    return True


def export_tensorrt_workflow(
    onnx_path: str = "optimization/models/yolo_detector.onnx",
    engine_path: str = "optimization/models/yolo_detector.engine",
    fp16: bool = True
):
    """High-level TensorRT export with cross-platform fallback guidance."""
    if not os.path.exists(onnx_path):
        print(f"[trt] ONNX not found at {onnx_path}, exporting first...")
        from optimization.export_onnx import export_yolo_to_onnx
        onnx_path = export_yolo_to_onnx()

    print(f"\n--- TensorRT optimization ---")
    print(f"onnx:      {onnx_path}")
    print(f"engine:    {engine_path}")
    print(f"precision: {'FP16' if fp16 else 'FP32'}")

    success = build_tensorrt_engine_python(onnx_path, engine_path, fp16=fp16)
    if not success:
        success = build_tensorrt_engine_trtexec(onnx_path, engine_path, fp16=fp16)

    if not success:
        print("\n" + "-" * 65)
        print("TensorRT requires NVIDIA CUDA hardware (Linux/Windows).")
        print("On macOS, CoreML and ONNX Runtime provide hardware acceleration.")
        print("To compile on an NVIDIA GPU:")
        print("  1. docker compose -f docker/docker-compose.yml up")
        print(f"  2. trtexec --onnx={onnx_path} --saveEngine={engine_path} --fp16")
        print("  3. or use: docker/colab_tensorrt_demo.ipynb")
        print("-" * 65 + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export and compile TensorRT engine")
    parser.add_argument("--onnx", type=str, default="optimization/models/yolo_detector.onnx")
    parser.add_argument("--engine", type=str, default="optimization/models/yolo_detector.engine")
    parser.add_argument("--fp16", action="store_true", default=True)
    args = parser.parse_args()

    export_tensorrt_workflow(args.onnx, args.engine, args.fp16)
