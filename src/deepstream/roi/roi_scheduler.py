import math
import time

from dataclasses import dataclass
from threading import RLock


@dataclass
class ROIState:

    source_id: int

    roi_id: str

    target_fps: float

    priority: int

    enabled: bool = True

    next_due_time: float = None

    last_infer_time: float = None

    inference_count: int = 0

    last_frame_number: int = None

    @property
    def interval(self):

        return 1.0 / self.target_fps


class ROIScheduler:

    def __init__(self):

        self.states = {}

        self.lock = RLock()

    # ========================================
    # UPDATE CONFIG
    # ========================================

    def update_config(
        self,
        source_id,
        rois,
        source_fps
    ):

        source_fps = float(source_fps)

        if not math.isfinite(source_fps) or source_fps <= 0:
            raise ValueError("Invalid source FPS")

        with self.lock:

            active_keys = set()

            for roi in rois:

                roi_id = roi["id"]

                key = (
                    source_id,
                    roi_id
                )

                active_keys.add(key)

                target_fps = float(
                    roi.get(
                        "target_fps",
                        source_fps
                    )
                )

                if (
                    not math.isfinite(target_fps)
                    or target_fps <= 0
                ):
                    raise ValueError(
                        f"Invalid FPS for ROI {roi_id}"
                    )

                target_fps = min(
                    target_fps,
                    source_fps
                )

                priority = int(
                    roi.get("priority", 2)
                )

                if priority not in (1, 2, 3, 4):
                    raise ValueError(
                        "Priority must be between 1 and 4"
                    )

                enabled = roi.get(
                    "enabled", True
                )

                state = self.states.get(key)

                if state is None:

                    state = ROIState(
                        source_id=source_id,
                        roi_id=roi_id,
                        target_fps=target_fps,
                        priority=priority,
                        enabled=enabled
                    )

                    self.states[key] = state

                else:

                    if (
                        state.target_fps != target_fps
                        or state.enabled != enabled
                    ):

                        state.next_due_time = None

                    state.target_fps = target_fps

                    state.priority = priority

                    state.enabled = enabled

            # Remove deleted ROIs

            removed_keys = [
                key
                for key in self.states
                if (
                    key[0] == source_id
                    and key not in active_keys
                )
            ]

            for key in removed_keys:

                del self.states[key]

            print(
                f"[SCHEDULER] Camera {source_id} "
                f"updated: {len(active_keys)} ROIs",
                flush=True
            )

    # ========================================
    # GET DUE ROIS
    # ========================================

    def get_due_rois(
        self,
        source_id,
        frame_number,
        frame_time=None
    ):

        now = (
            time.monotonic()
            if frame_time is None
            else frame_time
        )

        due_rois = []

        with self.lock:

            for key, state in self.states.items():

                if key[0] != source_id:
                    continue

                if not state.enabled:
                    continue

                if (
                    state.last_frame_number
                    == frame_number
                ):
                    continue

                if state.next_due_time is not None:

                    if now + 1e-6 < state.next_due_time:
                        continue

                overdue = (
                    max(
                        0.0,
                        now - state.next_due_time
                    )
                    if state.next_due_time is not None
                    else 0.0
                )

                due_rois.append({
                    "source_id": source_id,
                    "roi_id": state.roi_id,
                    "target_fps": state.target_fps,
                    "priority": state.priority,
                    "overdue": overdue
                })

        # Priority Aging:
        # Increase priority based on waiting time.

        due_rois.sort(
            key=lambda roi: (
                -(
                    roi["priority"]
                    + roi["overdue"]
                ),
                roi["roi_id"]
            )
        )

        return due_rois

    # ========================================
    # MARK SUCCESSFUL INFERENCE
    # ========================================

    def mark_inferred(
        self,
        source_id,
        roi_id,
        frame_number,
        frame_time
    ):

        key = (
            source_id,
            roi_id
        )

        with self.lock:

            state = self.states.get(key)

            if state is None:
                return

            if state.last_frame_number == frame_number:
                return

            state.last_frame_number = frame_number

            state.last_infer_time = frame_time

            state.inference_count += 1

            interval = state.interval

            if state.next_due_time is None:

                state.next_due_time = (
                    frame_time + interval
                )

                return

            missed_intervals = max(
                1,
                math.floor(
                    (
                        frame_time
                        - state.next_due_time
                        + 1e-6
                    ) / interval
                ) + 1
            )

            state.next_due_time += (
                missed_intervals * interval
            )

    # ========================================
    # GET STATISTICS
    # ========================================

    def get_statistics(
        self,
        source_id=None
    ):

        statistics = []

        with self.lock:

            for key, state in self.states.items():

                if source_id is not None:

                    if key[0] != source_id:
                        continue

                statistics.append({
                    "source_id": state.source_id,
                    "roi_id": state.roi_id,
                    "target_fps": state.target_fps,
                    "priority": state.priority,
                    "enabled": state.enabled,
                    "inference_count": state.inference_count,
                    "last_infer_time": state.last_infer_time,
                    "next_due_time": state.next_due_time
                })

        return statistics

    # ========================================
    # RESET CAMERA TIMELINE
    # ========================================

    def reset_source(self, source_id):

        with self.lock:

            for key, state in self.states.items():

                if key[0] != source_id:
                    continue

                state.next_due_time = None

                state.last_infer_time = None

                state.last_frame_number = None
