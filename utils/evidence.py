import cv2
import os
from datetime import datetime

SAVE_DIR = "evidence"
os.makedirs(SAVE_DIR, exist_ok=True)


def capture_violation(frame, violation):

    x1, y1, x2, y2 = map(int, violation["bbox"])

    img = frame.copy()

    cv2.rectangle(img, (x1,y1), (x2,y2), (0,0,255), 3)

    cv2.putText(img, "VIOLATION", (x1, y1-10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)

    filename = f"{SAVE_DIR}/signal_jump_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.jpg"

    cv2.imwrite(filename, img)

    print(f"[EVIDENCE SAVED] {filename}")