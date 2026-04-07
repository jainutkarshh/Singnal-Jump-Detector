import cv2
import numpy as np
from ultralytics import YOLO
from utils.tracker import VehicleTracker


class SignalJumpingDetector:
    """
    Detects signal-jump violations from a front-mounted dashcam.

    Violation logic — ALL three gates must pass in sequence:
        Gate 1  →  Signal is RED  (smoothed over SIG_CONFIRM frames)
        Gate 2  →  Vehicle was CONFIRMED STOPPED (still for MIN_STILL_FRAMES)
        Gate 3  →  Vehicle then MOVED (centroid shifted ≥ JUMP_PX from locked position)

    A standing car satisfies Gate 1 + Gate 2 but never Gate 3 → zero false positives.
    """

    # ── tunables ──────────────────────────────────────────────────────────
    STOP_LINE_RATIO   = 0.65   # stop line at 65% of frame height
    LINE_BUFFER       = 40     # px below stop line = bottom of zone

    LK_STILL_THRESH   = 1.8    # LK magnitude below this → vehicle is still
                               # raise to 2.5–3.0 if your camera vibrates a lot
    MIN_STILL_FRAMES  = 20     # consecutive still frames to confirm stopped (~0.7 s @ 30fps)
    JUMP_PX           = 40     # centroid must shift this many px to be a "jump"

    SIG_CONFIRM       = 8      # consecutive red detections  → declare RED
    SIG_LOSE          = 10     # consecutive non-red frames  → clear RED

    VIOLATION_COOLDOWN = 60    # frames to ignore a vehicle after capturing it

    VEHICLE_CLS = 0            # class id for vehicle in your model
    RED_CLS     = 1            # class id for red  light
    GREEN_CLS   = 2            # class id for green light

    # ─────────────────────────────────────────────────────────────────────

    def __init__(self, model_path):
        self.model   = YOLO(model_path)
        self.tracker = VehicleTracker()

        # optical flow
        self.prev_gray = None

        # per-vehicle state  {tid: value}
        self._still_count       = {}
        self._confirmed_stopped = {}
        self._stopped_centroid  = {}   # (cx, cy) locked when car confirmed stopped
        self._violation_logged  = {}
        self._cooldown          = {}
        self._prev_centroid     = {}   # for debugging only

        # signal smoother
        self._red_streak   = 0
        self._green_streak = 0
        self._signal_state = "unknown"

    # ──────────────────────────────────────────────────────────────────────
    #  INTERNAL HELPERS
    # ──────────────────────────────────────────────────────────────────────

    def _smooth_signal(self, raw_red: bool, raw_green: bool) -> str:
        """
        Returns the smoothed signal colour.
        Needs SIG_CONFIRM consecutive red   detections to declare 'red'.
        Needs SIG_LOSE   consecutive !red   frames      to clear  'red'.
        Holds state when nothing is detected (handles brief occlusions).
        """
        if raw_red:
            self._red_streak   += 1
            self._green_streak  = 0
        elif raw_green:
            self._green_streak += 1
            self._red_streak    = 0
        # no detection → hold both streaks (intentional)

        if self._red_streak   >= self.SIG_CONFIRM:
            self._signal_state = "red"
        if self._green_streak >= self.SIG_LOSE:
            self._signal_state = "green"

        return self._signal_state

    def _init_vehicle(self, tid):
        """Create default state for a newly seen vehicle ID."""
        self._still_count[tid]       = 0
        self._confirmed_stopped[tid] = False
        self._stopped_centroid[tid]  = None
        self._violation_logged[tid]  = False
        self._cooldown[tid]          = 0
        self._prev_centroid[tid]     = None

    def _reset_stop_state(self, tid):
        """
        Called when light turns green or vehicle leaves the zone.
        Clears the stop cycle so the vehicle can be re-evaluated next red phase.
        Does NOT reset violation_logged mid-cooldown.
        """
        self._still_count[tid]       = 0
        self._confirmed_stopped[tid] = False
        self._stopped_centroid[tid]  = None
        if self._cooldown[tid] == 0:          # only reset flag when cooldown done
            self._violation_logged[tid] = False

    def _compute_lk_magnitude(self, prev_gray, curr_gray, bbox) -> float:
        """
        Lucas-Kanade optical flow over the vehicle ROI.
        Returns mean magnitude of all tracked point displacements.
        Uses full 2-D magnitude (sqrt(dx²+dy²)), not just dy.
        """
        x1, y1, x2, y2 = map(int, bbox)
        roi_prev = prev_gray[y1:y2, x1:x2]
        roi_curr = curr_gray[y1:y2, x1:x2]

        if roi_prev.size == 0 or roi_curr.size == 0:
            return 0.0

        p0 = cv2.goodFeaturesToTrack(roi_prev, maxCorners=15,
                                     qualityLevel=0.3, minDistance=5)
        if p0 is None:
            return 0.0

        p1, status, _ = cv2.calcOpticalFlowPyrLK(roi_prev, roi_curr, p0, None)
        if p1 is None:
            return 0.0

        good_new = p1[status.ravel() == 1].reshape(-1, 2)   # (N,1,2) → (N,2)
        good_old = p0[status.ravel() == 1].reshape(-1, 2)
        if len(good_new) == 0:
            return 0.0

        delta = good_new - good_old                          # now safely (N,2)
        magnitudes = np.sqrt(delta[:, 0] ** 2 + delta[:, 1] ** 2)
        return float(np.mean(magnitudes))

    # ──────────────────────────────────────────────────────────────────────
    #  MAIN PUBLIC METHOD
    # ──────────────────────────────────────────────────────────────────────

    def process_frame(self, frame):
        """
        Process one frame.

        Returns
        -------
        violations   : list of dicts  {"bbox": [x1,y1,x2,y2], "tid": int}
        light_color  : str  "red" | "green" | "unknown"
        stop_line_y  : int  pixel Y of stop line
        buffer_line_y: int  pixel Y of buffer line
        detections   : dict {"vehicles": [...], "red_lights": [...], "green_lights": [...]}
        """
        h, w = frame.shape[:2]

        # ── 1. Run YOLO + tracker ──────────────────────────────────────
        results = self.model.track(
            frame,
            conf=0.3,
            imgsz=640,
            persist=True,
            verbose=False,
        )[0]

        vehicles     = []
        red_lights   = []
        green_lights = []

        for box in results.boxes:
            cls  = int(box.cls[0])
            bbox = box.xyxy[0].tolist()
            x1, y1, x2, y2 = bbox
            if (x2 - x1) < 20 or (y2 - y1) < 20:
                continue
            obj = {"bbox": bbox, "cls": cls}
            if   cls == self.VEHICLE_CLS: vehicles.append(obj)
            elif cls == self.RED_CLS:     red_lights.append(obj)
            elif cls == self.GREEN_CLS:   green_lights.append(obj)

        # ── 2. Smooth signal colour ────────────────────────────────────
        light_color = self._smooth_signal(
            raw_red   = len(red_lights)   > 0,
            raw_green = len(green_lights) > 0,
        )

        # ── 3. Zone geometry ───────────────────────────────────────────
        stop_line_y   = int(h * self.STOP_LINE_RATIO)
        buffer_line_y = stop_line_y + self.LINE_BUFFER

        # ── 4. Optical flow frame ──────────────────────────────────────
        curr_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # ── 5. Per-vehicle state machine ───────────────────────────────
        tracked    = self.tracker.update(results)
        violations = []

        for tid, bbox in tracked:
            x1, y1, x2, y2 = bbox

            # initialise state for new IDs
            if tid not in self._still_count:
                self._init_vehicle(tid)

            # centroid (stable; avoids YOLO bbox jitter of ±4–6 px on y2)
            cx = int((x1 + x2) / 2)
            cy = int((y1 + y2) / 2)

            # ── cooldown tick ──────────────────────────────────────────
            if self._cooldown[tid] > 0:
                self._cooldown[tid] -= 1
                self._prev_centroid[tid] = (cx, cy)
                continue

            # ── LK magnitude ──────────────────────────────────────────
            lk_mag = 0.0
            if self.prev_gray is not None:
                lk_mag = self._compute_lk_magnitude(self.prev_gray, curr_gray, bbox)

            # ── zone check ────────────────────────────────────────────
            # centroid must be inside the stop zone (between stop line and buffer+margin)
            in_stop_zone = (stop_line_y <= cy <= buffer_line_y + 60)

            # ── gate 0: must be red AND in zone ───────────────────────
            if light_color != "red" or not in_stop_zone:
                self._reset_stop_state(tid)
                self._prev_centroid[tid] = (cx, cy)
                continue

            # ────────────────────────────────────────────────────────
            # From here: signal IS red  AND  vehicle IS in the zone
            # ────────────────────────────────────────────────────────

            vehicle_is_still = (lk_mag < self.LK_STILL_THRESH)

            # ── Gate 1: accumulate still frames ───────────────────────
            if vehicle_is_still:
                self._still_count[tid] += 1
            else:
                # Slowly drain counter — one moving frame doesn't erase
                # several seconds of confirmed stillness
                self._still_count[tid] = max(0, self._still_count[tid] - 2)

            # ── Gate 2: promote to confirmed-stopped ──────────────────
            if (self._still_count[tid] >= self.MIN_STILL_FRAMES
                    and not self._confirmed_stopped[tid]):
                self._confirmed_stopped[tid] = True
                self._stopped_centroid[tid]  = (cx, cy)   # lock rest position

            # ── Gate 3: check for jump (only if confirmed stopped) ────
            if (self._confirmed_stopped[tid]
                    and not self._violation_logged[tid]
                    and self._stopped_centroid[tid] is not None):

                sc           = self._stopped_centroid[tid]
                displacement = np.hypot(cx - sc[0], cy - sc[1])

                if displacement >= self.JUMP_PX:
                    print(
                        f"[VIOLATION] ID {tid} | "
                        f"LK={lk_mag:.2f} | "
                        f"displacement={displacement:.1f}px | "
                        f"signal={light_color}"
                    )
                    violations.append({"bbox": bbox, "tid": tid})
                    self._violation_logged[tid] = True
                    self._cooldown[tid]         = self.VIOLATION_COOLDOWN

            # debug log (matches your original format, extended)
            print(
                f"ID {tid} | lk={lk_mag:.2f} | still={self._still_count[tid]} | "
                f"confirmed={self._confirmed_stopped[tid]} | "
                f"signal={light_color} | zone={in_stop_zone}"
            )

            self._prev_centroid[tid] = (cx, cy)

        # ── 6. Carry forward grayscale frame ──────────────────────────
        self.prev_gray = curr_gray

        return violations, light_color, stop_line_y, buffer_line_y, {
            "vehicles":    vehicles,
            "red_lights":  red_lights,
            "green_lights": green_lights,
        }