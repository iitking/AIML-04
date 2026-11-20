"""
Classical lane detection using OpenCV.

Pipeline: color/gradient thresholding -> BEV warp -> sliding window
histogram -> 2nd-order polynomial fit -> curvature + offset -> overlay.
"""

from typing import Dict, Optional, Tuple
import cv2
import numpy as np


class ClassicalLaneDetector:
    def __init__(
        self,
        img_size: Tuple[int, int] = (1280, 720),
        ym_per_pix: float = 30.0 / 720.0,
        xm_per_pix: float = 3.7 / 700.0,
        departure_thresh_m: float = 0.45
    ):
        self.img_w, self.img_h = img_size
        self.ym_per_pix = ym_per_pix
        self.xm_per_pix = xm_per_pix
        self.departure_thresh_m = departure_thresh_m

        self.left_fit_history = []
        self.right_fit_history = []
        self.max_history = 5

        self._init_perspective_transforms()

    def _init_perspective_transforms(self):
        """Compute perspective warp matrix M and its inverse."""
        w, h = self.img_w, self.img_h

        src = np.float32([
            [w * 0.43, h * 0.65],
            [w * 0.57, h * 0.65],
            [w * 0.92, h * 0.95],
            [w * 0.08, h * 0.95]
        ])
        dst = np.float32([
            [w * 0.20, 0.0],
            [w * 0.80, 0.0],
            [w * 0.80, h],
            [w * 0.20, h]
        ])

        self.M = cv2.getPerspectiveTransform(src, dst)
        self.Minv = cv2.getPerspectiveTransform(dst, src)

    def warp_to_bev(self, img: np.ndarray) -> np.ndarray:
        """Warp front camera image to bird's eye view."""
        return cv2.warpPerspective(img, self.M, (self.img_w, self.img_h), flags=cv2.INTER_LINEAR)

    def unwarp_from_bev(self, bev_img: np.ndarray) -> np.ndarray:
        """Project BEV back to front camera perspective."""
        return cv2.warpPerspective(bev_img, self.Minv, (self.img_w, self.img_h), flags=cv2.INTER_LINEAR)

    def threshold_lane_pixels(self, img_bgr: np.ndarray) -> np.ndarray:
        """Extract binary lane features via color + gradient thresholding."""
        hls = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HLS)
        l_channel = hls[:, :, 1]
        s_channel = hls[:, :, 2]
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

        # Sobel X on L-channel for vertical edges
        sobelx = cv2.Sobel(l_channel, cv2.CV_64F, 1, 0, ksize=3)
        abs_sobelx = np.absolute(sobelx)
        max_sobel = np.max(abs_sobelx) if np.max(abs_sobelx) > 0 else 1.0
        scaled_sobel = np.uint8(255 * abs_sobelx / max_sobel)
        sxbinary = np.zeros_like(scaled_sobel)
        sxbinary[(scaled_sobel >= 25) & (scaled_sobel <= 255)] = 1

        # S-channel for yellow markings
        s_binary = np.zeros_like(s_channel)
        s_binary[(s_channel >= 100) & (s_channel <= 255)] = 1

        # white line threshold
        white_binary = np.zeros_like(l_channel)
        white_binary[(l_channel >= 180) | (gray >= 190)] = 1

        combined = np.zeros_like(sxbinary)
        combined[(sxbinary == 1) | (s_binary == 1) | (white_binary == 1)] = 1
        return combined

    def fit_polynomial(self, binary_warped: np.ndarray) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], np.ndarray]:
        """Sliding window search + 2nd-order polynomial fit: x = Ay^2 + By + C."""
        histogram = np.sum(binary_warped[binary_warped.shape[0] // 2:, :], axis=0)
        midpoint = int(histogram.shape[0] // 2)

        leftx_base = np.argmax(histogram[:midpoint])
        rightx_base = np.argmax(histogram[midpoint:]) + midpoint

        if leftx_base < 10:
            leftx_base = int(self.img_w * 0.25)
        if rightx_base > self.img_w - 10:
            rightx_base = int(self.img_w * 0.75)

        nwindows = 9
        window_height = int(binary_warped.shape[0] // nwindows)
        margin = 80
        minpix = 40

        nonzero = binary_warped.nonzero()
        nonzeroy = np.array(nonzero[0])
        nonzerox = np.array(nonzero[1])

        leftx_current = leftx_base
        rightx_current = rightx_base

        left_lane_inds = []
        right_lane_inds = []

        out_img = np.dstack((binary_warped, binary_warped, binary_warped)) * 255

        for window in range(nwindows):
            win_y_low = binary_warped.shape[0] - (window + 1) * window_height
            win_y_high = binary_warped.shape[0] - window * window_height

            win_xleft_low = leftx_current - margin
            win_xleft_high = leftx_current + margin
            win_xright_low = rightx_current - margin
            win_xright_high = rightx_current + margin

            cv2.rectangle(out_img, (win_xleft_low, win_y_low), (win_xleft_high, win_y_high), (0, 255, 0), 2)
            cv2.rectangle(out_img, (win_xright_low, win_y_low), (win_xright_high, win_y_high), (0, 255, 0), 2)

            good_left_inds = ((nonzeroy >= win_y_low) & (nonzeroy < win_y_high) &
                              (nonzerox >= win_xleft_low) & (nonzerox < win_xleft_high)).nonzero()[0]
            good_right_inds = ((nonzeroy >= win_y_low) & (nonzeroy < win_y_high) &
                               (nonzerox >= win_xright_low) & (nonzerox < win_xright_high)).nonzero()[0]

            left_lane_inds.append(good_left_inds)
            right_lane_inds.append(good_right_inds)

            if len(good_left_inds) > minpix:
                leftx_current = int(np.mean(nonzerox[good_left_inds]))
            if len(good_right_inds) > minpix:
                rightx_current = int(np.mean(nonzerox[good_right_inds]))

        left_lane_inds = np.concatenate(left_lane_inds)
        right_lane_inds = np.concatenate(right_lane_inds)

        leftx = nonzerox[left_lane_inds]
        lefty = nonzeroy[left_lane_inds]
        rightx = nonzerox[right_lane_inds]
        righty = nonzeroy[right_lane_inds]

        left_fit = None
        right_fit = None

        if len(leftx) > 100:
            left_fit = np.polyfit(lefty, leftx, 2)
            self.left_fit_history.append(left_fit)
            if len(self.left_fit_history) > self.max_history:
                self.left_fit_history.pop(0)
            left_fit = np.mean(self.left_fit_history, axis=0)

        if len(rightx) > 100:
            right_fit = np.polyfit(righty, rightx, 2)
            self.right_fit_history.append(right_fit)
            if len(self.right_fit_history) > self.max_history:
                self.right_fit_history.pop(0)
            right_fit = np.mean(self.right_fit_history, axis=0)

        return left_fit, right_fit, out_img

    def measure_curvature_and_offset(self, left_fit: Optional[np.ndarray], right_fit: Optional[np.ndarray]) -> Tuple[float, float]:
        """Compute road curvature (m) and vehicle lateral offset (m)."""
        y_eval = self.img_h - 1
        ploty = np.linspace(0, self.img_h - 1, self.img_h)

        left_curverad = 1000.0
        right_curverad = 1000.0

        if left_fit is not None:
            leftx = left_fit[0] * ploty ** 2 + left_fit[1] * ploty + left_fit[2]
            left_fit_cr = np.polyfit(ploty * self.ym_per_pix, leftx * self.xm_per_pix, 2)
            left_curverad = ((1 + (2 * left_fit_cr[0] * y_eval * self.ym_per_pix + left_fit_cr[1]) ** 2) ** 1.5) / \
                            max(1e-6, np.absolute(2 * left_fit_cr[0]))

        if right_fit is not None:
            rightx = right_fit[0] * ploty ** 2 + right_fit[1] * ploty + right_fit[2]
            right_fit_cr = np.polyfit(ploty * self.ym_per_pix, rightx * self.xm_per_pix, 2)
            right_curverad = ((1 + (2 * right_fit_cr[0] * y_eval * self.ym_per_pix + right_fit_cr[1]) ** 2) ** 1.5) / \
                             max(1e-6, np.absolute(2 * right_fit_cr[0]))

        if left_fit is not None and right_fit is not None:
            avg_curvature_m = float((left_curverad + right_curverad) / 2.0)
            left_bottom_x = left_fit[0] * (y_eval ** 2) + left_fit[1] * y_eval + left_fit[2]
            right_bottom_x = right_fit[0] * (y_eval ** 2) + right_fit[1] * y_eval + right_fit[2]
            lane_center_x = (left_bottom_x + right_bottom_x) / 2.0
            car_center_x = self.img_w / 2.0
            offset_m = float((car_center_x - lane_center_x) * self.xm_per_pix)
        elif left_fit is not None:
            avg_curvature_m = float(left_curverad)
            offset_m = 0.0
        elif right_fit is not None:
            avg_curvature_m = float(right_curverad)
            offset_m = 0.0
        else:
            avg_curvature_m = 1000.0
            offset_m = 0.0

        return avg_curvature_m, offset_m

    def render_lane_overlay(
        self,
        original_img: np.ndarray,
        left_fit: Optional[np.ndarray],
        right_fit: Optional[np.ndarray],
        curvature_m: float,
        offset_m: float
    ) -> np.ndarray:
        """Draw the detected drivable corridor and unwarp onto the camera frame."""
        h, w = self.img_h, self.img_w
        ploty = np.linspace(0, h - 1, h)
        warp_zero = np.zeros((h, w, 3), dtype=np.uint8)

        if left_fit is not None and right_fit is not None:
            left_fitx = left_fit[0] * ploty ** 2 + left_fit[1] * ploty + left_fit[2]
            right_fitx = right_fit[0] * ploty ** 2 + right_fit[1] * ploty + right_fit[2]

            pts_left = np.array([np.transpose(np.vstack([left_fitx, ploty]))])
            pts_right = np.array([np.flipud(np.transpose(np.vstack([right_fitx, ploty])))])
            pts = np.hstack((pts_left, pts_right))

            cv2.fillPoly(warp_zero, np.int_([pts]), (0, 200, 50))
            cv2.polylines(warp_zero, np.int_([pts_left]), isClosed=False, color=(255, 0, 0), thickness=25)
            cv2.polylines(warp_zero, np.int_([pts_right]), isClosed=False, color=(0, 0, 255), thickness=25)

        unwarped_lane = self.unwarp_from_bev(warp_zero)
        result = cv2.addWeighted(original_img, 1.0, unwarped_lane, 0.4, 0)
        return result

    def detect(self, img_bgr: np.ndarray) -> Dict:
        """Run the full classical lane detection pipeline on a frame."""
        if (img_bgr.shape[1], img_bgr.shape[0]) != (self.img_w, self.img_h):
            resized = cv2.resize(img_bgr, (self.img_w, self.img_h))
        else:
            resized = img_bgr

        binary = self.threshold_lane_pixels(resized)
        warped_binary = self.warp_to_bev(binary)
        left_fit, right_fit, bev_debug = self.fit_polynomial(warped_binary)
        curvature_m, offset_m = self.measure_curvature_and_offset(left_fit, right_fit)
        departure_warning = abs(offset_m) > self.departure_thresh_m
        annotated_img = self.render_lane_overlay(resized, left_fit, right_fit, curvature_m, offset_m)

        return {
            "left_fit": left_fit,
            "right_fit": right_fit,
            "curvature_m": curvature_m,
            "offset_m": offset_m,
            "departure_warning": departure_warning,
            "annotated_frame": annotated_img,
            "bev_debug": bev_debug,
            "warped_binary": warped_binary
        }
