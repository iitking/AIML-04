"""Monocular depth estimation using MiDaS for metric distance recovery."""

import time
from typing import Optional, Tuple
import cv2
import numpy as np
import torch


class MiDaSDepthEstimator:
    """MiDaS-based monocular depth with geometric fallback."""

    def __init__(
        self,
        model_type: str = "MiDaS_small",
        device: Optional[str] = None
    ):
        self.model_type = model_type

        if device is None or device == "auto":
            if torch.cuda.is_available():
                self.device = torch.device("cuda")
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                self.device = torch.device("mps")
            else:
                self.device = torch.device("cpu")
        else:
            self.device = torch.device(device)

        print(f"[midas] loading {model_type} on {self.device}")
        self.model = None
        self.transform = None
        self._load_midas_model()

    def _load_midas_model(self):
        """Load MiDaS from torch hub, fall back to geometric depth if unavailable."""
        try:
            self.model = torch.hub.load("intel-isl/MiDaS", self.model_type, trust_repo=True, verbose=False)
            midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms", trust_repo=True, verbose=False)
            if self.model_type == "DPT_Large" or self.model_type == "DPT_Hybrid":
                self.transform = midas_transforms.dpt_transform
            else:
                self.transform = midas_transforms.small_transform

            self.model.to(self.device)
            self.model.eval()
            print(f"[midas] loaded {self.model_type} from torch hub")
        except Exception as e:
            print(f"[midas] hub unavailable, using geometric depth engine ({e})")
            self.model = None

    def estimate_depth(self, img_bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
        """
        Run monocular depth on a BGR image.

        Returns:
            depth_map: normalized disparity (H, W) in [0, 1], 1.0 = closest
            depth_colored: BGR colorized visualization
            latency_ms: inference time
        """
        h, w = img_bgr.shape[:2]
        t0 = time.perf_counter()

        if self.model is not None and self.transform is not None:
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            input_batch = self.transform(img_rgb).to(self.device)

            with torch.no_grad():
                prediction = self.model(input_batch)
                prediction = torch.nn.functional.interpolate(
                    prediction.unsqueeze(1),
                    size=(h, w),
                    mode="bicubic",
                    align_corners=False
                ).squeeze()

                depth_raw = prediction.cpu().numpy()

            d_min = np.min(depth_raw)
            d_max = np.max(depth_raw)
            depth_map = (depth_raw - d_min) / max(1e-6, (d_max - d_min))
        else:
            # geometric road-plane estimation: lower in frame = closer
            y_indices = np.linspace(0, 1, h)[:, None]
            horizon_y = 0.48
            depth_map = np.clip((y_indices - horizon_y) / (1.0 - horizon_y), 0.05, 1.0)
            depth_map = np.repeat(depth_map, w, axis=1).astype(np.float32)

            gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) / 255.0
            depth_map = np.clip(0.7 * depth_map + 0.3 * (1.0 - gray), 0.0, 1.0)

        t1 = time.perf_counter()
        latency_ms = (t1 - t0) * 1000.0

        depth_u8 = (depth_map * 255).astype(np.uint8)
        depth_colored = cv2.applyColorMap(depth_u8, cv2.COLORMAP_INFERNO)

        return depth_map, depth_colored, latency_ms
