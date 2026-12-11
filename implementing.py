import cv2
import numpy as np
import math
from collections import deque, Counter

# ---------------- Settings ----------------
USE_ROI = True                 # Only look for the hand inside a box (reduces background noise)
ROI = (350, 50, 600, 350)      # x1, y1, x2, y2 (in the mirrored frame)
MIN_AREA = 3000                # Ignore contours smaller than this
SMOOTHING = 10                 # Number of frames used for majority-vote smoothing

LOWER_SKIN = np.array([0, 20, 70], dtype=np.uint8)
UPPER_SKIN = np.array([20, 255, 255], dtype=np.uint8)

GESTURES = {
    0: "Fist",
    1: "Pointing",
    2: "Peace / Victory",
    3: "Three",
    4: "Four",
    5: "Open Palm",
}


def angle_between(start, end, far):
    """Angle (radians) at the 'far' point of a convexity defect."""
    a = math.dist(end, start)
    b = math.dist(start, far)
    c = math.dist(end, far)
    if b == 0 or c == 0:
        return math.pi
    cos_val = (b ** 2 + c ** 2 - a ** 2) / (2 * b * c)
    return math.acos(max(-1.0, min(1.0, cos_val)))


def count_fingers(contour, frame_draw=None, offset=(0, 0)):
    """
    Count raised fingers using convexity defects.
    Each valley between two fingers is a defect with a sharp angle (< 90 deg),
    so fingers = valleys + 1.
    Returns (finger_count, solidity).
    """
    hull_points = cv2.convexHull(contour)
    hull_area = cv2.contourArea(hull_points)
    solidity = cv2.contourArea(contour) / hull_area if hull_area > 0 else 0

    hull_idx = cv2.convexHull(contour, returnPoints=False)
    if hull_idx is None or len(hull_idx) < 4:
        return 0, solidity

    try:
        defects = cv2.convexityDefects(contour, hull_idx)
    except cv2.error:
        return 0, solidity
    if defects is None:
        return 0, solidity

    _, _, _, bbox_h = cv2.boundingRect(contour)
    min_depth = 0.12 * bbox_h  # valley must be deep enough to be between fingers

    valleys = 0
    ox, oy = offset
    for s, e, f, d in defects[:, 0]:
        start = tuple(contour[s][0])
        end = tuple(contour[e][0])
        far = tuple(contour[f][0])
        depth = d / 256.0

        if angle_between(start, end, far) <= math.pi / 2 and depth > min_depth:
            valleys += 1
            if frame_draw is not None:
                cv2.circle(frame_draw, (far[0] + ox, far[1] + oy), 6, (255, 0, 0), -1)

    if valleys == 0:
        # Either a closed fist or a single extended finger
        return (0 if solidity > 0.85 else 1), solidity
    return min(valleys + 1, 5), solidity


def classify(fingers):
    return GESTURES.get(fingers, "Unknown")


def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    history = deque(maxlen=SMOOTHING)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Failed to capture image.")
            break

        frame = cv2.flip(frame, 1)  # Mirror so it feels natural

        if USE_ROI:
            x1, y1, x2, y2 = ROI
            roi_img = frame[y1:y2, x1:x2]
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 0), 2)
            offset = (x1, y1)
        else:
            roi_img = frame
            offset = (0, 0)

        # Skin segmentation
        blurred = cv2.GaussianBlur(roi_img, (7, 7), 0)
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, LOWER_SKIN, UPPER_SKIN)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        result = cv2.bitwise_and(roi_img, roi_img, mask=mask)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        gesture_text = "No hand"
        if contours:
            max_contour = max(contours, key=cv2.contourArea)
            if cv2.contourArea(max_contour) > MIN_AREA:
                ox, oy = offset

                # Bounding box + center point
                x, y, w, h = cv2.boundingRect(max_contour)
                cv2.rectangle(frame, (x + ox, y + oy), (x + w + ox, y + h + oy), (0, 255, 0), 2)
                cx, cy = x + w // 2 + ox, y + h // 2 + oy
                cv2.circle(frame, (cx, cy), 5, (0, 0, 255), -1)

                # Draw contour and convex hull
                shifted = max_contour + np.array([[ox, oy]])
                hull = cv2.convexHull(shifted)
                cv2.drawContours(frame, [shifted], -1, (0, 255, 255), 2)
                cv2.drawContours(frame, [hull], -1, (0, 128, 255), 2)

                # Recognize gesture
                fingers, solidity = count_fingers(max_contour, frame, offset)
                history.append(fingers)

                # Majority vote over recent frames to avoid flickering
                stable = Counter(history).most_common(1)[0][0]
                gesture_text = f"{classify(stable)} ({stable} fingers)"
            else:
                history.clear()
        else:
            history.clear()

        cv2.putText(frame, f"Gesture: {gesture_text}", (10, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        cv2.imshow("Original Frame", frame)
        cv2.imshow("Filtered Frame", result)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()