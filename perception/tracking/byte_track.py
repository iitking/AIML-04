"""ByteTrack multi-object tracker for autonomous driving."""

from enum import Enum
from typing import List, Optional, Tuple
import numpy as np

from perception.tracking.kalman_filter import KalmanBoxTracker
from perception.tracking.matching import box_iou_batch, linear_assignment


class TrackState(Enum):
    New = 0
    Tracked = 1
    Lost = 2
    Removed = 3


class STrack:
    """Single object track managed by ByteTrack."""
    shared_kalman = KalmanBoxTracker()
    _count = 0

    def __init__(self, tlbr: np.ndarray, score: float, class_id: int = 0, class_name: str = "car"):
        self._tlbr = np.asarray(tlbr, dtype=np.float32)
        self.kalman_filter: Optional[KalmanBoxTracker] = None
        self.mean: Optional[np.ndarray] = None
        self.covariance: Optional[np.ndarray] = None
        self.is_activated = False

        self.score = float(score)
        self.class_id = int(class_id)
        self.class_name = str(class_name)
        self.tracklet_len = 0
        self.state = TrackState.New

        self.track_id = 0
        self.frame_id = 0
        self.start_frame = 0
        self.history: List[Tuple[float, float]] = []
        self.velocity = (0.0, 0.0)

    @classmethod
    def next_id(cls) -> int:
        cls._count += 1
        return cls._count

    @classmethod
    def reset_id(cls):
        cls._count = 0

    @staticmethod
    def tlbr_to_xyah(tlbr: np.ndarray) -> np.ndarray:
        w = tlbr[2] - tlbr[0]
        h = tlbr[3] - tlbr[1]
        x = tlbr[0] + w / 2.0
        y = tlbr[1] + h / 2.0
        a = w / max(1e-6, h)
        return np.array([x, y, a, h], dtype=np.float32)

    @staticmethod
    def xyah_to_tlbr(xyah: np.ndarray) -> np.ndarray:
        w = xyah[2] * xyah[3]
        h = xyah[3]
        x1 = xyah[0] - w / 2.0
        y1 = xyah[1] - h / 2.0
        x2 = xyah[0] + w / 2.0
        y2 = xyah[1] + h / 2.0
        return np.array([x1, y1, x2, y2], dtype=np.float32)

    @property
    def tlbr(self) -> np.ndarray:
        if self.mean is None:
            return self._tlbr
        return self.xyah_to_tlbr(self.mean[:4])

    @property
    def center(self) -> Tuple[float, float]:
        box = self.tlbr
        return float((box[0] + box[2]) / 2.0), float((box[1] + box[3]) / 2.0)

    def activate(self, kalman_filter: KalmanBoxTracker, frame_id: int):
        self.kalman_filter = kalman_filter
        self.track_id = self.next_id()
        measurement = self.tlbr_to_xyah(self._tlbr)
        self.mean, self.covariance = self.kalman_filter.initiate(measurement)
        self.tracklet_len = 0
        self.state = TrackState.Tracked
        self.is_activated = True
        self.frame_id = frame_id
        self.start_frame = frame_id
        self.history.append(self.center)

    def re_activate(self, new_track: "STrack", frame_id: int, new_id: bool = False):
        measurement = self.tlbr_to_xyah(new_track.tlbr)
        self.mean, self.covariance = self.kalman_filter.update(self.mean, self.covariance, measurement)
        self.tracklet_len = 0
        self.state = TrackState.Tracked
        self.is_activated = True
        self.frame_id = frame_id
        if new_id:
            self.track_id = self.next_id()
        self.score = new_track.score
        self.class_id = new_track.class_id
        self.class_name = new_track.class_name
        self._record_history()

    def update(self, new_track: "STrack", frame_id: int):
        self.frame_id = frame_id
        self.tracklet_len += 1
        measurement = self.tlbr_to_xyah(new_track.tlbr)
        self.mean, self.covariance = self.kalman_filter.update(self.mean, self.covariance, measurement)
        self.state = TrackState.Tracked
        self.is_activated = True
        self.score = new_track.score
        self.class_id = new_track.class_id
        self.class_name = new_track.class_name
        self._record_history()

    def predict(self):
        if self.mean is not None and self.covariance is not None:
            self.mean, self.covariance = self.kalman_filter.predict(self.mean, self.covariance)

    def mark_lost(self):
        self.state = TrackState.Lost

    def mark_removed(self):
        self.state = TrackState.Removed

    def _record_history(self):
        pt = self.center
        self.history.append(pt)
        if len(self.history) > 40:
            self.history.pop(0)
        if len(self.history) >= 2:
            p1 = self.history[-2]
            p2 = self.history[-1]
            self.velocity = (p2[0] - p1[0], p2[1] - p1[1])


class ByteTracker:
    """Manages the full lifecycle of multiple object tracks."""

    def __init__(
        self,
        track_thresh: float = 0.50,
        track_low_thresh: float = 0.15,
        new_track_thresh: float = 0.60,
        match_thresh: float = 0.80,
        track_buffer: int = 30,
        frame_rate: int = 30
    ):
        self.track_thresh = track_thresh
        self.track_low_thresh = track_low_thresh
        self.new_track_thresh = new_track_thresh
        self.match_thresh = match_thresh
        self.max_time_lost = int(frame_rate / 30.0 * track_buffer)

        self.kalman_filter = KalmanBoxTracker()
        self.tracked_stracks: List[STrack] = []
        self.lost_stracks: List[STrack] = []
        self.removed_stracks: List[STrack] = []
        self.frame_id = 0

    def update(self, detections: np.ndarray, class_names: Optional[List[str]] = None) -> List[STrack]:
        """
        Update tracks with new detections.
        detections: (N, 6) array [x1, y1, x2, y2, score, class_id]
        """
        self.frame_id += 1
        activated_stracks = []
        refind_stracks = []
        lost_stracks = []
        removed_stracks = []

        if len(detections) == 0:
            dets = np.empty((0, 6))
        else:
            dets = np.asarray(detections)

        scores = dets[:, 4] if len(dets) > 0 else np.array([])
        remain_inds = scores >= self.track_thresh
        inds_low = (scores < self.track_thresh) & (scores >= self.track_low_thresh)

        dets_first = dets[remain_inds]
        dets_second = dets[inds_low]

        detections_first = [
            STrack(d[:4], d[4], int(d[5]), class_names[int(d[5])] if class_names and int(d[5]) < len(class_names) else "obj")
            for d in dets_first
        ]
        detections_second = [
            STrack(d[:4], d[4], int(d[5]), class_names[int(d[5])] if class_names and int(d[5]) < len(class_names) else "obj")
            for d in dets_second
        ]

        unconfirmed = []
        tracked_stracks = []
        for track in self.tracked_stracks:
            if not track.is_activated:
                unconfirmed.append(track)
            else:
                tracked_stracks.append(track)

        strack_pool = joint_stracks(tracked_stracks, self.lost_stracks)

        for track in strack_pool:
            track.predict()

        # first association: high-score detections
        boxes_pool = np.array([t.tlbr for t in strack_pool]) if strack_pool else np.empty((0, 4))
        boxes_first = np.array([t.tlbr for t in detections_first]) if detections_first else np.empty((0, 4))
        iou_matrix = box_iou_batch(boxes_pool, boxes_first)
        cost_matrix = 1.0 - iou_matrix

        matches, u_track, u_detection = linear_assignment(cost_matrix, thresh=self.match_thresh)

        for itracked, idet in matches:
            track = strack_pool[itracked]
            det = detections_first[idet]
            if track.state == TrackState.Tracked:
                track.update(det, self.frame_id)
                activated_stracks.append(track)
            else:
                track.re_activate(det, self.frame_id, new_id=False)
                refind_stracks.append(track)

        # second association: low-score detections with remaining tracks
        r_tracked_stracks = [strack_pool[i] for i in u_track if strack_pool[i].state == TrackState.Tracked]
        boxes_r_tracked = np.array([t.tlbr for t in r_tracked_stracks]) if r_tracked_stracks else np.empty((0, 4))
        boxes_second = np.array([t.tlbr for t in detections_second]) if detections_second else np.empty((0, 4))

        iou_matrix_sec = box_iou_batch(boxes_r_tracked, boxes_second)
        cost_matrix_sec = 1.0 - iou_matrix_sec

        matches_sec, u_track_sec, _ = linear_assignment(cost_matrix_sec, thresh=0.5)

        for itracked, idet in matches_sec:
            track = r_tracked_stracks[itracked]
            det = detections_second[idet]
            if track.state == TrackState.Tracked:
                track.update(det, self.frame_id)
                activated_stracks.append(track)
            else:
                track.re_activate(det, self.frame_id, new_id=False)
                refind_stracks.append(track)

        for it in u_track_sec:
            track = r_tracked_stracks[it]
            if track.state != TrackState.Lost:
                track.mark_lost()
                lost_stracks.append(track)

        # handle remaining unmatched high-score detections
        detections_rem = [detections_first[i] for i in u_detection]
        boxes_unconfirmed = np.array([t.tlbr for t in unconfirmed]) if unconfirmed else np.empty((0, 4))
        boxes_rem = np.array([t.tlbr for t in detections_rem]) if detections_rem else np.empty((0, 4))

        iou_rem = box_iou_batch(boxes_unconfirmed, boxes_rem)
        matches_rem, u_unconfirmed, u_detection_final = linear_assignment(1.0 - iou_rem, thresh=0.7)

        for itracked, idet in matches_rem:
            unconfirmed[itracked].update(detections_rem[idet], self.frame_id)
            activated_stracks.append(unconfirmed[itracked])

        for it in u_unconfirmed:
            track = unconfirmed[it]
            track.mark_removed()
            removed_stracks.append(track)

        # init new tracks
        for inew in u_detection_final:
            track = detections_rem[inew]
            if track.score >= self.new_track_thresh:
                track.activate(self.kalman_filter, self.frame_id)
                activated_stracks.append(track)

        # update track pools
        for track in self.lost_stracks:
            if self.frame_id - track.frame_id > self.max_time_lost:
                track.mark_removed()
                removed_stracks.append(track)

        self.tracked_stracks = [t for t in self.tracked_stracks if t.state == TrackState.Tracked]
        self.tracked_stracks = joint_stracks(self.tracked_stracks, activated_stracks)
        self.tracked_stracks = joint_stracks(self.tracked_stracks, refind_stracks)
        self.lost_stracks = sub_stracks(self.lost_stracks, self.tracked_stracks)
        self.lost_stracks.extend(lost_stracks)
        self.lost_stracks = sub_stracks(self.lost_stracks, self.removed_stracks)
        self.removed_stracks.extend(removed_stracks)

        output_stracks = [track for track in self.tracked_stracks if track.is_activated]
        return output_stracks


def joint_stracks(tlista: List[STrack], tlistb: List[STrack]) -> List[STrack]:
    exists = {t.track_id: 1 for t in tlista}
    res = list(tlista)
    for t in tlistb:
        if t.track_id not in exists:
            exists[t.track_id] = 1
            res.append(t)
    return res


def sub_stracks(tlista: List[STrack], tlistb: List[STrack]) -> List[STrack]:
    stracks = {t.track_id: t for t in tlista}
    for t in tlistb:
        tid = t.track_id
        if tid in stracks:
            del stracks[tid]
    return list(stracks.values())
