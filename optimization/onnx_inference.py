"""ONNX Runtime accelerated inference engine for the perception stack."""

import time
from typing import List, Optional, Tuple
import cv2
import numpy as np
import onnxruntime as ort


class ONNXDetector:
    def __init__(
        self,
        onnx_model_path: str = "optimization/models/yolo_detector.onnx",
        conf_thresh: float = 0.40,
        iou_thresh: float = 0.45
    ):
        self.onnx_model_path = onnx_model_path
        self.conf_thresh = conf_thresh
        self.iou_thresh = iou_thresh

        available_providers = ort.get_available_providers()
        selected_providers = []

        if "CUDAExecutionProvider" in available_providers:
            selected_providers.append("CUDAExecutionProvider")
        if "CoreMLExecutionProvider" in available_providers:
            selected_providers.append("CoreMLExecutionProvider")
        selected_providers.append("CPUExecutionProvider")

        print(f"[onnx] providers: {selected_providers}")
        session_options = ort.SessionOptions()
        session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.session = ort.InferenceSession(
            self.onnx_model_path,
            sess_options=session_options,
            providers=selected_providers
        )

        model_inputs = self.session.get_inputs()
        self.input_name = model_inputs[0].name
        self.input_shape = model_inputs[0].shape
        self.input_h = self.input_shape[2] if isinstance(self.input_shape[2], int) else 640
        self.input_w = self.input_shape[3] if isinstance(self.input_shape[3], int) else 640

        model_outputs = self.session.get_outputs()
        self.output_names = [out.name for out in model_outputs]

    def preprocess(self, img_bgr: np.ndarray) -> Tuple[np.ndarray, float, Tuple[int, int]]:
        """Letterbox resize and normalize to [0, 1] CHW tensor."""
        h, w = img_bgr.shape[:2]
        r = min(self.input_h / h, self.input_w / w)
        new_unpad = (int(round(w * r)), int(round(h * r)))
        dw, dh = self.input_w - new_unpad[0], self.input_h - new_unpad[1]
        dw, dh = dw / 2, dh / 2

        if (w, h) != new_unpad:
            resized = cv2.resize(img_bgr, new_unpad, interpolation=cv2.INTER_LINEAR)
        else:
            resized = img_bgr

        top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
        left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
        padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))

        blob = padded[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
        blob = np.expand_dims(blob, axis=0)
        return blob, r, (dw, dh)

    def detect(self, img_bgr: np.ndarray) -> Tuple[np.ndarray, float]:
        """Run ONNX inference and return (detections, latency_ms)."""
        blob, ratio, (dw, dh) = self.preprocess(img_bgr)

        t0 = time.perf_counter()
        outputs = self.session.run(self.output_names, {self.input_name: blob})
        t1 = time.perf_counter()
        latency_ms = (t1 - t0) * 1000.0

        # parse [1, 84, 8400] -> 4 bbox + 80 class scores
        output = outputs[0]
        if output.shape[1] < output.shape[2]:
            output = np.transpose(output, (0, 2, 1))

        preds = output[0]
        boxes = preds[:, :4]
        scores_all = preds[:, 4:]

        class_ids = np.argmax(scores_all, axis=1)
        confidences = np.max(scores_all, axis=1)

        mask = confidences >= self.conf_thresh
        valid_boxes = boxes[mask]
        valid_conf = confidences[mask]
        valid_cls = class_ids[mask]

        if len(valid_boxes) == 0:
            return np.empty((0, 6), dtype=np.float32), latency_ms

        # xywh -> xyxy
        cx = valid_boxes[:, 0]
        cy = valid_boxes[:, 1]
        w = valid_boxes[:, 2]
        h = valid_boxes[:, 3]

        x1 = (cx - w / 2 - dw) / ratio
        y1 = (cy - h / 2 - dh) / ratio
        x2 = (cx + w / 2 - dw) / ratio
        y2 = (cy + h / 2 - dh) / ratio

        boxes_xyxy = np.column_stack([x1, y1, x2, y2])
        indices = cv2.dnn.NMSBoxes(boxes_xyxy.tolist(), valid_conf.tolist(), self.conf_thresh, self.iou_thresh)

        detections = []
        if len(indices) > 0:
            for idx in indices.flatten():
                detections.append([
                    boxes_xyxy[idx, 0],
                    boxes_xyxy[idx, 1],
                    boxes_xyxy[idx, 2],
                    boxes_xyxy[idx, 3],
                    valid_conf[idx],
                    valid_cls[idx]
                ])

        dets_array = np.array(detections, dtype=np.float32) if detections else np.empty((0, 6), dtype=np.float32)
        return dets_array, latency_ms
