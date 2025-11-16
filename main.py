import cv2
import math
import numpy as np
from cvzone.HandTrackingModule import HandDetector

# Optional imports (virtual mouse). If missing, feature is disabled.
try:
    import pyautogui
    from screeninfo import get_monitors
    monitor = get_monitors()[0]
    SCREEN_W, SCREEN_H = monitor.width, monitor.height
    PY_AUTO = True
except Exception:
    PY_AUTO = False

# ---------- Camera & detector ----------
cap = cv2.VideoCapture(0)
cap.set(3, 1280)
cap.set(4, 720)
detector = HandDetector(detectionCon=0.7, maxHands=2)

# ---------- Image to manipulate ----------
img1_original = cv2.imread("one.jpg")
if img1_original is None:
    raise FileNotFoundError("one.jpg not found — put your image named 'one.jpg' in the project folder.")
h1, w1, _ = img1_original.shape

# ---------- State variables ----------
startDist = None
angleStart = None
scale = 0
rotation = 0
cx, cy = 400, 300

brightness_level = 1.0
draw_points = []
draw_mode = False
crop_mode = False
mouse_mode = False
brightness_mode = False

crop_start = None
crop_rect = None

# utility: clamp
def clamp(a, lo, hi):
    return max(lo, min(a, hi))

# ---------- Main loop ----------
while True:
    success, img = cap.read()
    if not success:
        break

    hands, img = detector.findHands(img)  # old cvzone API
    img_display = img.copy()

    # ---------- TWO-HAND GESTURES: zoom / rotate / reset ----------
    if len(hands) == 2:
        hand1 = hands[0]
        hand2 = hands[1]
        lm1 = hand1["lmList"]
        lm2 = hand2["lmList"]
        f1 = detector.fingersUp(hand1)
        f2 = detector.fingersUp(hand2)

        # index tip coords
        x1, y1 = lm1[8][0], lm1[8][1]
        x2, y2 = lm2[8][0], lm2[8][1]

        # ZOOM: both index up
        if f1[1] == 1 and f2[1] == 1:
            length, info, img = detector.findDistance((x1, y1), (x2, y2), img)
            if startDist is None:
                startDist = length
            scale = int((length - startDist) // 2)
            cx, cy = info[4:]
        else:
            startDist = None

        # ROTATE: both index up (angle between index tips)
        if f1[1] == 1 and f2[1] == 1:
            angle = math.degrees(math.atan2(y2 - y1, x2 - x1))
            if angleStart is None:
                angleStart = angle
            rotation = angle - angleStart
        else:
            angleStart = None

        # RESET: bring index tips close together
        dist, _, _ = detector.findDistance((x1, y1), (x2, y2), img)
        if dist < 40:
            scale = 0
            rotation = 0
            cx, cy = 400, 300
            brightness_level = 1.0
            draw_points.clear()
            draw_mode = False
            crop_mode = False
            mouse_mode = False
            brightness_mode = False
            crop_start = None
            crop_rect = None

    # ---------- ONE-HAND GESTURES: drag / toggles / draw / brightness / mouse ----------
    elif len(hands) == 1:
        hand = hands[0]
        lm = hand["lmList"]
        f = detector.fingersUp(hand)

        # DRAG image (index finger only)
        if f == [0, 1, 0, 0, 0]:
            x, y = lm[8][0], lm[8][1]
            cx, cy = x, y

        # ---- TOGGLE DRAW MODE ----
        # Activate drawing: Thumb + Index + Middle up => [1,1,1,0,0]
        if f == [1, 1, 1, 0, 0] and not draw_mode:
            draw_mode = True
        # Deactivate drawing: fist => [0,0,0,0,0]
        if f == [0, 0, 0, 0, 0] and draw_mode:
            draw_mode = False

        # When draw_mode is ON, draw with index tip
        if draw_mode and f[1] == 1:
            draw_points.append((lm[8][0], lm[8][1]))

        # ---- TOGGLE CROP MODE ----
        # Enter crop mode when thumb and index are up and touching (pinch). We detect pinch by small distance.
        if f[0] == 1 and f[1] == 1:
            # check pinch distance between thumb tip (4) and index tip (8)
            tx, ty = lm[4][0], lm[4][1]
            ix, iy = lm[8][0], lm[8][1]
            pinch_dist = math.hypot(tx - ix, ty - iy)
            if pinch_dist < 40 and not crop_mode:
                crop_mode = True
                crop_start = (ix, iy)
            # while crop_mode active, update crop rectangle to current index pos
            if crop_mode:
                crop_rect = (crop_start[0], crop_start[1], ix, iy)

        # Finish crop: make fist
        if f == [0, 0, 0, 0, 0] and crop_mode:
            # apply crop if rect exists
            if crop_rect:
                xA, yA, xB, yB = crop_rect
                x1c, x2c = sorted([int(xA), int(xB)])
                y1c, y2c = sorted([int(yA), int(yB)])
                # clamp
                x1c = clamp(x1c, 0, img.shape[1])
                x2c = clamp(x2c, 0, img.shape[1])
                y1c = clamp(y1c, 0, img.shape[0])
                y2c = clamp(y2c, 0, img.shape[0])
                if x2c - x1c > 20 and y2c - y1c > 20:
                    # crop original image permanently
                    img1_original = img1_original[y1c:y2c, x1c:x2c]
                    h1, w1, _ = img1_original.shape
            crop_mode = False
            crop_start = None
            crop_rect = None

        # ---- TOGGLE VIRTUAL MOUSE ----
        # Activate: four fingers up (no thumb) => [0,1,1,1,1]
        if f == [0, 1, 1, 1, 1] and not mouse_mode:
            if PY_AUTO:
                mouse_mode = True
            else:
                mouse_mode = False  # can't enable if pyautogui missing
        # Deactivate: fist
        if f == [0, 0, 0, 0, 0] and mouse_mode:
            mouse_mode = False

        # Move physical mouse when mouse_mode active
        if mouse_mode and PY_AUTO:
            ix, iy = lm[8][0], lm[8][1]
            mx = np.interp(ix, [0, 1280], [0, SCREEN_W])
            my = np.interp(iy, [0, 720], [0, SCREEN_H])
            try:
                pyautogui.moveTo(mx, my)
            except Exception:
                pass

        # ---- TOGGLE BRIGHTNESS MODE ----
        # Activate brightness mode: all five fingers up => [1,1,1,1,1]
        if f == [1, 1, 1, 1, 1] and not brightness_mode:
            brightness_mode = True
        # Deactivate brightness mode: fist
        if f == [0, 0, 0, 0, 0] and brightness_mode:
            brightness_mode = False

        # When brightness mode active, control brightness by vertical position of index
        if brightness_mode:
            iy = lm[8][1]
            # map iy (0..720) to brightness (3.0 .. 0.2)
            brightness_level = np.interp(iy, [0, 720], [3.0, 0.2])
            brightness_level = float(clamp(brightness_level, 0.2, 3.0))

    # ---------- APPLY TRANSFORMS (resize / rotate / brightness / paste) ----------
    try:
        newH = max(50, ((h1 + scale) // 2) * 2)
        newW = max(50, ((w1 + scale) // 2) * 2)
        img_resized = cv2.resize(img1_original, (newW, newH))

        # rotate
        center = (newW // 2, newH // 2)
        rotMat = cv2.getRotationMatrix2D(center, rotation, 1)
        img_rot = cv2.warpAffine(img_resized, rotMat, (newW, newH))

        # brightness
        img_rot = np.clip(img_rot.astype(np.float32) * brightness_level, 0, 255).astype(np.uint8)

        # paste on frame
        y1 = max(int(cy - newH // 2), 0)
        y2 = min(int(cy + newH // 2), img.shape[0])
        x1 = max(int(cx - newW // 2), 0)
        x2 = min(int(cx + newW // 2), img.shape[1])

        img_display[y1:y2, x1:x2] = img_rot[0:(y2 - y1), 0:(x2 - x1)]

    except Exception:
        pass

    # ---------- Draw overlays: draw_points, crop rect & mode labels ----------
    # draw user drawings
    for p in draw_points:
        cv2.circle(img_display, (int(p[0]), int(p[1])), 6, (0, 0, 255), -1)

    # draw crop rectangle preview
    if crop_rect:
        xA, yA, xB, yB = crop_rect
        cv2.rectangle(img_display, (int(xA), int(yA)), (int(xB), int(yB)), (0, 255, 255), 2)

    # mode status text
    status_y = 30
    modes = [
        ("DRAW", draw_mode),
        ("CROP", crop_mode),
        ("MOUSE", mouse_mode and PY_AUTO),
        ("BRIGHT", brightness_mode)
    ]
    x_text = 10
    for name, on in modes:
        color = (0, 255, 0) if on else (0, 120, 255)
        cv2.putText(img_display, f"{name}:{'ON' if on else 'OFF'}", (x_text, status_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        x_text += 150

    # hint for pyautogui absence
    if mouse_mode and not PY_AUTO:
        cv2.putText(img_display, "pyautogui/screeninfo not installed: MOUSE disabled", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    cv2.imshow("Advanced Gesture (toggles)", img_display)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
