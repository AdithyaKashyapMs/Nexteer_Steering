"""Driver detector demo

Features:
- Interactive pygame steering wheel (keyboard fallback)
- Automatic camera open by default (unless --no-camera)
- Optional camera mode: uses OpenCV to estimate wheel angle (HoughLinesP) with EMA smoothing
- Virtual camera preview: generate simulated camera frames from the rendered wheel
- Optional wheel image generator: `--generate-wheel out.png` to produce a stylized wheel PNG

Usage examples:
  python3 detect_driver.py                # keyboard-only (camera auto-opened if available)
  python3 detect_driver.py --no-camera    # force no camera
  python3 detect_driver.py --virtual-camera  # show simulated camera preview
  python3 detect_driver.py --generate-wheel wheel.png --wheel-size 800
"""

import argparse
import math
import sys
import time

try:
    import pygame
except Exception:
    print('pygame is required. Install with: pip install pygame')
    raise

import os
import numpy as np

# pandas/joblib are optional if you want model predictions
try:
    import pandas as pd
except Exception:
    pd = None

try:
    import joblib
except Exception:
    joblib = None


def try_import_cv2():
    try:
        import cv2

        return cv2
    except Exception:
        return None


def estimate_angle_from_frame(cv2, frame):
    """Estimate a dominant line angle in degrees from a BGR frame using HoughLinesP.

    Returns angle in degrees (-180..180] or None.
    Frame expected as a BGR numpy array (H, W, 3)
    """
    try:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        small = cv2.GaussianBlur(gray, (7, 7), 0)
        edges = cv2.Canny(small, 50, 150)
        lines = cv2.HoughLinesP(edges, rho=1, theta=np.pi / 180, threshold=50, minLineLength=60, maxLineGap=20)
        if lines is None:
            return None

        best = None
        best_len = 0
        for l in lines.reshape(-1, 4):
            x1, y1, x2, y2 = l
            length = (x2 - x1) ** 2 + (y2 - y1) ** 2
            if length > best_len:
                best_len = length
                best = (x1, y1, x2, y2)

        if best is None:
            return None

        x1, y1, x2, y2 = best
        ang = math.degrees(math.atan2((y2 - y1), (x2 - x1)))
        ang = ((ang + 180) % 360) - 180
        return ang
    except Exception:
        return None


def angular_diff_signed(a, b):
    return ((a - b + 180) % 360) - 180


def draw_wheel(surface, center, rim_radius=200, angle_deg=0, marker_color=None):
    """Draw a stylized steering wheel on the provided pygame surface.

    - surface: pygame.Surface
    - center: (x,y)
    - rim_radius: int
    - angle_deg: rotation angle in degrees
    - marker_color: (r,g,b) or None
    """
    cx, cy = center
    # rim shadow
    pygame.draw.circle(surface, (200, 200, 200), (cx + 6, cy + 6), rim_radius + 8)
    # rim base
    pygame.draw.circle(surface, (30, 30, 30), (cx, cy), rim_radius + 2)
    pygame.draw.circle(surface, (40, 40, 40), (cx, cy), rim_radius, 8)

    angle_rad = math.radians(angle_deg)
    # tick marks
    for a in range(0, 360, 15):
        ta = math.radians(a) + angle_rad
        outer = (int(cx + (rim_radius - 6) * math.cos(ta)), int(cy + (rim_radius - 6) * math.sin(ta)))
        inner_len = 18 if a % 90 == 0 else 10
        inner = (int(cx + (rim_radius - 6 - inner_len) * math.cos(ta)), int(cy + (rim_radius - 6 - inner_len) * math.sin(ta)))
        color = (220, 220, 220) if a % 90 == 0 else (180, 180, 180)
        pygame.draw.line(surface, color, inner, outer, 3 if a % 90 == 0 else 2)

    # spokes
    spoke_lengths = [rim_radius - 80, rim_radius - 60, rim_radius - 90]
    for i, offset in enumerate([0, 120, 240]):
        a = math.radians(offset) + angle_rad
        ex = int(cx + spoke_lengths[i] * math.cos(a))
        ey = int(cy + spoke_lengths[i] * math.sin(a))
        pygame.draw.line(surface, (30, 30, 30), (cx, cy), (ex, ey), 10)

    # hub
    pygame.draw.circle(surface, (10, 10, 10), (cx, cy), 34)
    pygame.draw.circle(surface, (80, 80, 80), (cx, cy), 28)
    pygame.draw.circle(surface, (20, 20, 20), (cx, cy), 12)

    # marker at top center (rotated with wheel)
    if marker_color:
        top_x = int(cx + (rim_radius - 8) * math.cos(angle_rad - math.pi / 2))
        top_y = int(cy + (rim_radius - 8) * math.sin(angle_rad - math.pi / 2))
        pygame.draw.circle(surface, marker_color, (top_x, top_y), 12)


def parse_color(s):
    if s is None:
        return None
    s = s.strip()
    if ',' in s:
        parts = [p.strip() for p in s.split(',')]
        return tuple(int(p) for p in parts)
    s = s.lstrip('#')
    if len(s) == 6:
        return tuple(int(s[i : i + 2], 16) for i in (0, 2, 4))
    raise ValueError('Invalid color')


def surface_to_bgr_array(surface):
    """Convert a pygame surface to a BGR numpy array (H,W,3) usable by OpenCV.

    Note: pygame.surfarray.array3d returns an array with shape (W,H,3) and RGB order.
    """
    arr = pygame.surfarray.array3d(surface)  # (W,H,3)
    arr = np.transpose(arr, (1, 0, 2))  # -> (H,W,3)
    # convert RGB to BGR
    arr = arr[:, :, ::-1].copy()
    return arr


def main(argv=None):
    parser = argparse.ArgumentParser(description='Driver detector (keyboard + optional camera + virtual preview)')
    parser.add_argument('--camera', action='store_true', help='Request webcam mode (will fall back to keyboard if unavailable)')
    parser.add_argument('--no-camera', action='store_true', help='Disable automatic camera open (camera is auto-opened by default)')
    parser.add_argument('--camera-index', type=int, default=0, help='Webcam index')
    parser.add_argument('--fps', type=int, default=30, help='Display FPS')
    parser.add_argument('--generate-wheel', help='Write a generated wheel PNG and exit')
    parser.add_argument('--wheel-size', type=int, default=800, help='Size for generated wheel image')
    parser.add_argument('--marker-color', help="Optional marker color for generated wheel (hex '#rrggbb' or 'r,g,b')")
    parser.add_argument('--virtual-camera', action='store_true', help='Show a virtual camera preview (simulated frames from the drawn wheel)')
    parser.add_argument('--blend', type=float, default=0.12, help='Blend factor for camera -> UI angle (0..1)')
    parser.add_argument('--record-file', help='CSV file to append training samples (angle,delta,state)')
    parser.add_argument('--state', type=int, default=0, choices=[0, 1], help='State label for recorded samples: 0=normal,1=drowsy')
    args = parser.parse_args(argv)

    # wheel generator mode
    if args.generate_wheel:
        pygame.init()
        size = args.wheel_size
        surf = pygame.Surface((size, size))
        surf.fill((245, 245, 245))
        marker = parse_color(args.marker_color) if args.marker_color else None
        draw_wheel(surf, (size // 2, size // 2), rim_radius=int(size * 0.45), angle_deg=0, marker_color=marker)
        try:
            pygame.image.save(surf, args.generate_wheel)
            print(f'Wrote virtual wheel to {args.generate_wheel}')
        except Exception as e:
            print('Failed saving image:', e)
        return

    cv2 = None
    cap = None

    # Attempt to open camera automatically unless explicitly disabled
    if not args.no_camera:
        cv2 = try_import_cv2()
        if cv2 is None:
            if args.camera:
                print("OpenCV (cv2) not available — install opencv-python or run with --no-camera")
            else:
                print("OpenCV not available; running with keyboard and virtual-camera fallbacks")
            cv2 = None
        else:
            cap = cv2.VideoCapture(args.camera_index)
            if not cap.isOpened():
                print(f"Could not open camera index {args.camera_index}; running with keyboard fallback")
                cap = None
            else:
                print(f"Camera opened (index={args.camera_index})")
    else:
        # user requested no camera
        if args.camera:
            # user also requested camera explicitly — try to honor it
            cv2 = try_import_cv2()
            if cv2 is None:
                print("OpenCV not available — cannot use camera")
            else:
                cap = cv2.VideoCapture(args.camera_index)
                if cap.isOpened():
                    print(f"Camera opened (index={args.camera_index})")
                else:
                    print(f"Could not open camera index {args.camera_index}; running with keyboard fallback")

    virtual_cam = bool(args.virtual_camera)
    if virtual_cam:
        print('Virtual camera enabled — preview will show simulated camera frames')

    # Initialize pygame UI
    pygame.init()
    WIDTH, HEIGHT = 1000, 700
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption('Driver State Detection')
    font = pygame.font.Font(None, 26)
    bigfont = pygame.font.Font(None, 36)
    clock = pygame.time.Clock()

    # load ML model if available
    model = None
    if joblib is not None and pd is not None:
        try:
            model = joblib.load('steering_model.pkl')
        except Exception:
            model = None
            print('⚠️ steering_model.pkl not found or failed to load — running without model predictions')
    else:
        if joblib is None:
            print('joblib not available; skipping model load')
        if pd is None:
            print('pandas not available; skipping model load')

    angle = 0.0
    prev_model_angle = 0.0
    ema_angle = None
    running = True
    # mouse drag state
    dragging = False
    drag_offset = 0.0

    print('Controls: drag mouse on wheel to steer. Camera auto-opened if available; use --no-camera to disable.')

    # small offscreen surface used for virtual camera frames
    vc_size = (320, 240)
    vc_surf = pygame.Surface(vc_size)

    # recording state
    recording = False
    record_file = args.record_file if hasattr(args, 'record_file') else None
    prev_saved_angle = None

    while running:
        camera_angle = None
        frame = None

        # If real camera is available, read it
        if cap is not None:
            try:
                ret, frame = cap.read()
                if not ret or frame is None:
                    frame = None
                else:
                    # First try hand-based detection (skin color contour centroid)
                    hand_angle = None
                    try:
                        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
                        lower = np.array([0, 48, 80], dtype=np.uint8)
                        upper = np.array([20, 255, 255], dtype=np.uint8)
                        mask = cv2.inRange(hsv, lower, upper)
                        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
                        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
                        mask = cv2.GaussianBlur(mask, (3, 3), 0)
                        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                        if contours:
                            best_cnt = max(contours, key=cv2.contourArea)
                            M = cv2.moments(best_cnt)
                            if M.get('m00', 0) != 0:
                                cx = int(M['m10'] / M['m00'])
                                cy = int(M['m01'] / M['m00'])
                                # map centroid to angle relative to frame center
                                h, w = frame.shape[:2]
                                m_ang = math.degrees(math.atan2(cy - h / 2.0, cx - w / 2.0)) + 90.0
                                m_ang = ((m_ang + 180) % 360) - 180
                                hand_angle = m_ang
                    except Exception:
                        hand_angle = None

                    # If hand detected, prefer it; otherwise fall back to Hough-based estimation
                    est = None
                    if hand_angle is not None:
                        est = hand_angle
                    else:
                        est = estimate_angle_from_frame(cv2, frame) if cv2 is not None else None

                    if est is not None:
                        if ema_angle is None:
                            ema_angle = est
                        else:
                            alpha = 0.25
                            diff = angular_diff_signed(est, ema_angle)
                            ema_angle = ema_angle + alpha * diff
                        camera_angle = ema_angle
            except Exception:
                frame = None

        # If virtual camera mode, render a small wheel into vc_surf and treat that as "frame"
        if virtual_cam:
            vc_surf.fill((60, 60, 60))
            # draw a smaller wheel whose angle tracks the current simulated 'angle' (for preview)
            draw_wheel(vc_surf, (vc_size[0] // 2, vc_size[1] // 2), rim_radius=min(vc_size) // 2 - 8, angle_deg=angle, marker_color=(200, 60, 60))
            # convert to BGR numpy array for preview and for running estimation (if cv2 available)
            frame = surface_to_bgr_array(vc_surf)
            if cv2 is not None:
                est = estimate_angle_from_frame(cv2, frame)
                if est is not None:
                    if ema_angle is None:
                        ema_angle = est
                    else:
                        alpha = 0.25
                        diff = angular_diff_signed(est, ema_angle)
                        ema_angle = ema_angle + alpha * diff
                    camera_angle = ema_angle
            else:
                # simple fallback: use the (negated) drawn wheel angle as camera estimate
                camera_angle = -angle

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.MOUSEBUTTONDOWN:
                # start dragging when left button pressed
                if event.button == 1:
                    mx, my = event.pos
                    cx, cy = (WIDTH // 2, HEIGHT // 2)
                    # compute mouse angle where top == 0 deg
                    m_ang = math.degrees(math.atan2(my - cy, mx - cx)) + 90.0
                    m_ang = ((m_ang + 180) % 360) - 180
                    # offset so that the wheel won't jump when starting drag
                    drag_offset = angular_diff_signed(angle, m_ang)
                    dragging = True
            elif event.type == pygame.MOUSEBUTTONUP:
                if event.button == 1:
                    dragging = False
            elif event.type == pygame.MOUSEMOTION:
                if dragging:
                    mx, my = event.pos
                    cx, cy = (WIDTH // 2, HEIGHT // 2)
                    m_ang = math.degrees(math.atan2(my - cy, mx - cx)) + 90.0
                    m_ang = ((m_ang + 180) % 360) - 180
                    # preserve offset so the wheel follows naturally
                    angle = m_ang + drag_offset
            elif event.type == pygame.KEYDOWN:
                # toggle recording
                if event.key == pygame.K_r:
                    if args.record_file is None:
                        print('No --record-file specified; use --record-file to enable recording')
                    else:
                        recording = not recording
                        if recording:
                            print(f'Started recording to {args.record_file} (state={args.state})')
                        else:
                            print(f'Stopped recording to {args.record_file}')

        # If camera provided an angle, blend it in; otherwise use mouse-driven angle (if dragging)
        if camera_angle is None:
            # not using camera: angle is controlled by mouse drag (or remains whatever it was)
            pass
        else:
            # blend camera angle into simulated angle for smoothness; invert sign to match wheel rotation
            blend = float(args.blend)
            angle = (1.0 - blend) * angle + blend * (-camera_angle)

        # normalize model-facing angle to (-180,180]
        model_angle = ((angle + 180) % 360) - 180
        delta = angular_diff_signed(model_angle, prev_model_angle)
        prev_model_angle = model_angle

        # predict if model available
        status = '(no model)'
        if model is not None and pd is not None:
            try:
                df_input = pd.DataFrame([[float(model_angle), float(delta)]], columns=['angle', 'delta'])
                pred = model.predict(df_input)[0]
                status = '⚠️ Drowsy' if int(pred) == 1 else '✅ Normal'
            except Exception as e:
                status = f'Err: {e}'

        # recording: if enabled, append a sample (angle, delta_since_last_saved, state)
        if getattr(args, 'record_file', None):
            if recording:
                try:
                    # ensure file exists and header is present
                    if not os.path.exists(args.record_file):
                        with open(args.record_file, 'w') as fh:
                            fh.write('angle,delta,state\n')
                    save_delta = angular_diff_signed(model_angle, prev_saved_angle) if prev_saved_angle is not None else 0.0
                    line = f"{model_angle:.3f},{save_delta:.3f},{int(args.state)}\n"
                    with open(args.record_file, 'a') as fh:
                        fh.write(line)
                    prev_saved_angle = model_angle
                except Exception:
                    # non-fatal: continue
                    pass

        # draw main UI
        screen.fill((245, 245, 245))
        draw_wheel(screen, (WIDTH // 2, HEIGHT // 2), rim_radius=260, angle_deg=model_angle, marker_color=(200, 60, 60))

        # draw camera / virtual preview at top-right
        preview_x = WIDTH - vc_size[0] - 20
        preview_y = 20
        if frame is not None:
            try:
                # frame is BGR; convert to RGB and scale for pygame preview
                arr = frame[:, :, ::-1].copy()
                surf = pygame.surfarray.make_surface(np.transpose(arr, (1, 0, 2)))
                surf = pygame.transform.scale(surf, vc_size)

                # overlay a semi-transparent wheel and detected-hand marker onto the preview
                overlay = pygame.Surface(vc_size, pygame.SRCALPHA)
                # draw wheel at center of preview
                draw_wheel(overlay, (vc_size[0] // 2, vc_size[1] // 2), rim_radius=min(vc_size) // 2 - 12, angle_deg=model_angle, marker_color=(200, 60, 60))

                # try to draw the detected hand centroid if available (we computed it on the original frame earlier)
                try:
                    # if hand detection set a centroid earlier, map it into preview coords
                    if 'cx' in locals() and 'cy' in locals() and cx is not None:
                        h, w = frame.shape[:2]
                        sx = int(cx * (vc_size[0] / float(w)))
                        sy = int(cy * (vc_size[1] / float(h)))
                        pygame.draw.circle(overlay, (255, 30, 30, 200), (sx, sy), 8)
                        # draw line from center to centroid
                        pygame.draw.line(overlay, (255, 30, 30, 160), (vc_size[0] // 2, vc_size[1] // 2), (sx, sy), 3)
                except Exception:
                    pass

                # composite overlay onto the camera surface
                surf.blit(overlay, (0, 0))
                screen.blit(surf, (preview_x, preview_y))
                # overlay border
                pygame.draw.rect(screen, (0, 0, 0), (preview_x, preview_y, vc_size[0], vc_size[1]), 2)
            except Exception:
                pass
        else:
            # placeholder box
            pygame.draw.rect(screen, (220, 220, 220), (preview_x, preview_y, vc_size[0], vc_size[1]))
            pygame.draw.rect(screen, (0, 0, 0), (preview_x, preview_y, vc_size[0], vc_size[1]), 2)
            txt = font.render('camera preview', True, (80, 80, 80))
            screen.blit(txt, (preview_x + 10, preview_y + 10))

        # statuses
        cam_state = 'ON' if (cap is not None or virtual_cam) else 'OFF'
        cam_text = f'Camera: {cam_state}'
        screen.blit(font.render(cam_text, True, (0, 0, 0)), (20, 20))

        screen.blit(bigfont.render(status, True, (0, 0, 0)), (20, 60))
        screen.blit(font.render(f'angle: {model_angle:.1f}  delta: {delta:.2f}', True, (0, 0, 0)), (20, 104))

        # small help
        screen.blit(font.render('LEFT / RIGHT = keyboard steer', True, (50, 50, 50)), (20, HEIGHT - 40))

        pygame.display.flip()
        clock.tick(args.fps)

    # cleanup
    if cap is not None:
        try:
            cap.release()
        except Exception:
            pass
    pygame.quit()


if __name__ == '__main__':
    main()
