import cv2
from detectors.signal_detector import SignalJumpingDetector
from utils.evidence import capture_violation

VIDEO_PATH = "tests/test_video1" \
".mp4"
MODEL_PATH = "models/signal.pt"

# ── colour palette ────────────────────────────────────────────────────────
CLR_STOP_LINE   = (0, 255, 255)    # yellow  — stop line
CLR_BUFFER_LINE = (0, 165, 255)    # orange  — buffer line
CLR_VEHICLE     = (255, 165, 0)    # orange  — normal vehicle box
CLR_CONFIRMED   = (0, 255, 150)    # green   — confirmed-stopped vehicle
CLR_VIOLATION   = (0, 0, 255)      # red     — violating vehicle
CLR_TEXT        = (255, 255, 255)  # white   — general text

detector = SignalJumpingDetector(MODEL_PATH)

cap = cv2.VideoCapture(VIDEO_PATH)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

if not cap.isOpened():
    raise IOError(f"Cannot open video: {VIDEO_PATH}")

print("[INFO] Running...  Press Q to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (960, 540))
    h, w  = frame.shape[:2]

    # ── run detector ──────────────────────────────────────────────────────
    violations, light_color, stop_line_y, buffer_line_y, detections = \
        detector.process_frame(frame)

    # ── draw stop / buffer lines ──────────────────────────────────────────
    cv2.line(frame, (0, stop_line_y),   (w, stop_line_y),   CLR_STOP_LINE,   2)
    cv2.line(frame, (0, buffer_line_y), (w, buffer_line_y), CLR_BUFFER_LINE, 1)
    cv2.putText(frame, "STOP",   (8, stop_line_y   - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, CLR_STOP_LINE,   1)
    cv2.putText(frame, "BUFFER", (8, buffer_line_y - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, CLR_BUFFER_LINE, 1)

    # ── signal colour indicator ───────────────────────────────────────────
    sig_bgr = (0, 0, 220)   if light_color == "red"   else \
              (0, 200, 0)   if light_color == "green" else \
              (180, 180, 0)
    cv2.rectangle(frame, (10, 10), (260, 52), (30, 30, 30), -1)
    cv2.putText(frame, f"LIGHT: {light_color.upper()}",
                (18, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, sig_bgr, 2)

    # ── draw all detected vehicles (non-violating) ────────────────────────
    violation_bboxes = {tuple(map(int, v["bbox"])) for v in violations}
    for v in detections["vehicles"]:
        x1, y1, x2, y2 = map(int, v["bbox"])
        if (x1, y1, x2, y2) not in violation_bboxes:
            cv2.rectangle(frame, (x1, y1), (x2, y2), CLR_VEHICLE, 2)

    # ── draw confirmed-stopped vehicles in a different colour ────────────
    # read internal state from detector to give visual feedback
    for tid, confirmed in detector._confirmed_stopped.items():
        if confirmed and tid in detector._still_count:
            # we don't have the bbox handy here, but the violation boxes cover it;
            # the vehicle box is already drawn above in orange.
            pass

    # ── draw violations ───────────────────────────────────────────────────
    for v in violations:
        x1, y1, x2, y2 = map(int, v["bbox"])
        tid = v.get("tid", "?")

        # flashing red box
        cv2.rectangle(frame, (x1, y1), (x2, y2), CLR_VIOLATION, 3)

        # label above the box
        cv2.putText(frame, f"SIGNAL JUMP  ID:{tid}",
                    (x1, max(y1 - 10, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, CLR_VIOLATION, 2)

        # numberplate zone highlight (lower 30% of bbox)
        plate_y1 = y1 + int((y2 - y1) * 0.68)
        cv2.rectangle(frame, (x1, plate_y1), (x2, y2), (0, 255, 255), 1)
        cv2.putText(frame, "PLATE", (x1 + 2, plate_y1 + 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)

        # save evidence
        capture_violation(frame, v)

    # ── frame counter ─────────────────────────────────────────────────────
    cv2.putText(frame, f"Violations: {len(violations)}",
                (w - 200, h - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, CLR_TEXT, 1)

    cv2.imshow("Signal Jump Detector", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
print("[INFO] Done.")