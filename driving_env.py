# driving_env.py
import os
import time
import datetime
import threading
import subprocess
from collections import deque

import cv2
import numpy as np
import gymnasium as gym
from ultralytics import YOLO
from adbnativeblitz import AdbFastScreenshots

# ----------------------------
# ADB helper functions
# ----------------------------
def adb_tap(x, y):
    """Tap at (x,y) using adb."""
    subprocess.run([
        "adb", "-s", "127.0.0.1:5555", "shell", "input", "tap", str(x), str(y)
    ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

def adb_hold(x, y, duration_ms):
    """Hold a touch (swipe from (x,y) to (x,y) for duration_ms)."""
    # Use shell string to avoid Windows quoting issues
    cmd = f"adb -s 127.0.0.1:5555 shell input swipe {x} {y} {x} {y} {int(duration_ms)}"
    subprocess.run(cmd, shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


# ----------------------------
# Driving Environment
# ----------------------------
class DrivingEnv(gym.Env):
    """
    Robust Gym environment wrapper around the emulator + YOLO detector.
    Replace previous driving_env.py with this.
    """

    def __init__(self,
                 model_path="my_model.pt",
                 adbx_path=r"C:\platform-tools\adb.exe",
                 device_serial="127.0.0.1:5555"):
        super().__init__()

        # ----- action / observation spaces -----
        # keep discrete 4 actions (you can expand later)
        self.action_space = gym.spaces.Discrete(4)
        # observation is grayscale 84x84x1
        self.observation_space = gym.spaces.Box(low=0, high=255, shape=(84, 84, 1), dtype=np.uint8)

        # ----- parameters you can tune -----
        self.skip_frames = 100                    # skip collisions for N frames after reset
        self.conf_thresh = 0.25                  # YOLO confidence threshold
        self.episode = 0
        self.min_box_area = 400                  # ignore tiny detection boxes (px^2)
        self.self_iou_thresh = 0.85              # if IoU with player box > this => likely self / ignore
        self.collision_intersection_ratio = 0.05 # collision if intersection pixels >= ratio * player_area
        self.debug_dir = "debug"
        os.makedirs(self.debug_dir, exist_ok=True)
        self.max_episode_steps = None            # optional truncate limit

        # (x1,y1,x2,y2) in screen coordinates; adjust if UI changes
        self.player_box = (700, 575, 900, 675)
        self.player_area = (self.player_box[2] - self.player_box[0]) * (self.player_box[3] - self.player_box[1])

        # ----- counters -----
        self.frames_since_reset = 0
        self.current_step = 0

        # ----- load YOLO model -----
        self.model = YOLO(model_path)

        # ----- start screenshots capture -----
        self.adbscreen = AdbFastScreenshots(
            adb_path=adbx_path,
            device_serial=device_serial,
            time_interval=179,
            width=1600,
            height=900,
            bitrate="20M",
            use_busybox=False,
            connect_to_device=True,
            screenshotbuffer=10,
            go_idle=0,
        )
        self.frame_queue = deque(maxlen=1)
        self.frame_thread = None
        self.running = True
        self.start_frame_capture()
        self.wait_for_frame(timeout=10.0)  # ensure we have at least one frame

    # ----------------------------
    # frame capture helpers
    # ----------------------------
    def start_frame_capture(self):
        """Run AdbFastScreenshots in a thread and push frames into a queue."""
        def capture_frames():
            with self.adbscreen as screen:
                for frame in screen:
                    if not self.running:
                        break
                    # defensive copy (sometimes the library reuses buffers)
                    self.frame_queue.append(frame.copy() if hasattr(frame, "copy") else frame)
        self.frame_thread = threading.Thread(target=capture_frames, daemon=True)
        self.frame_thread.start()

    def wait_for_frame(self, timeout=5.0):
        """Wait until we have at least one frame or timeout."""
        start = time.time()
        while time.time() - start < timeout:
            if len(self.frame_queue) > 0:
                return
            time.sleep(0.05)
        raise RuntimeError("Timeout waiting for initial frame from AdbFastScreenshots")

    def get_latest_frame(self):
        """Return the newest frame or a black frame if none."""
        try:
            return self.frame_queue[-1]
        except Exception:
            return np.zeros((900, 1600, 3), dtype=np.uint8)

    # ----------------------------
    # reset
    # ----------------------------
    def reset(self, seed=None, options=None):
        """
        Reset the game state by sending ADB taps (menu -> restart -> close ads -> start -> enter vehicle).
        Waits until the minimap arrow appears stable, then returns the processed initial observation.
        """
        super().reset(seed=seed)
        print("RESTARTING")

        self.episode += 1
        print(f"--- Starting Episode {self.episode} ---")

        # do taps that restart the scene (these coordinates are tuned to your game)
        # you should adjust timings/coordinates to match your emulator if needed
        try:
            adb_hold(1550, 50, 300)   # press pause/menu
            time.sleep(0.4)
            adb_hold(1100, 600, 900)  # press restart
            time.sleep(6)
            adb_hold(1300, 100, 300)  # close ad
            time.sleep(2)
            adb_hold(800, 600, 120)   # press Start
            time.sleep(0.5)
            adb_hold(1000, 700, 120)  # enter vehicle
        except Exception as e:
            print(f"[reset] ADB commands failed: {e}")

        # after the sequence, wait for the arrow to show up *stably* on minimap
        stable_required = 3   # require arrow present for N consecutive frames
        stable_count = 0
        start = time.time()
        timeout = 20.0
        last_valid_frame = None

        while time.time() - start < timeout:
            frame = self.get_latest_frame()
            if frame is None or frame.size == 0:
                time.sleep(0.2)
                continue

            last_valid_frame = frame
            mini = frame[25:225, 1225:1450]
            if mini is None or mini.size == 0:
                stable_count = 0
                time.sleep(0.2)
                continue

            # mask and HSV
            mask = np.zeros(mini.shape[:2], dtype="uint8")
            cv2.circle(mask, (mini.shape[1] // 2, mini.shape[0] // 2), 100, 255, -1)
            masked = cv2.bitwise_and(mini, mini, mask=mask)
            hsv = cv2.cvtColor(masked, cv2.COLOR_BGR2HSV)

            # red arrow detection (two hue ranges)
            lower1, upper1 = np.array([0,120,70]), np.array([10,255,255])
            lower2, upper2 = np.array([170,120,70]), np.array([180,255,255])
            m1 = cv2.inRange(hsv, lower1, upper1)
            m2 = cv2.inRange(hsv, lower2, upper2)
            arrow_mask = cv2.bitwise_or(m1, m2)
            arrow_small = cv2.erode(arrow_mask, np.ones((3,3), np.uint8), iterations=1)
            moments = cv2.moments(arrow_small)

            if moments.get('m00', 0) > 0:
                stable_count += 1
            else:
                # fallback: contour area
                contours, _ = cv2.findContours(arrow_small, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if contours and max((cv2.contourArea(c) for c in contours), default=0) > 80:
                    stable_count += 1
                else:
                    stable_count = 0

            if stable_count >= stable_required:
                break

            time.sleep(0.25)

        if last_valid_frame is None:
            # no frame; return blank obs to keep API consistent
            obs = np.zeros(self.observation_space.shape, dtype=np.uint8)
        else:
            obs = self.process_frame(last_valid_frame)

        # Reset counters so collision checks are skipped for a while
        self.frames_since_reset = 0
        self.current_step = 0

        return obs, {}

    # ----------------------------
    # main step function
    # ----------------------------
    def step(self, action):
        self.frames_since_reset = getattr(self, "frames_since_reset", 0) + 1

        # config defaults (you can set these in __init__ to tune)
        skip_frames = getattr(self, "skip_frames", 100)               # frames to skip collision checks after reset
        conf_thresh = getattr(self, "conf_thresh", 0.25)             # YOLO confidence threshold
        min_box_area = getattr(self, "min_box_area", 500)            # ignore tiny boxes
        self_iou_thresh = getattr(self, "self_iou_thresh", 0.6)      # ignore high-IoU detections (likely player's car)
        collision_intersection_px = getattr(self, "collision_intersection_px", 100)  # pixel overlap threshold
        debug_dir = getattr(self, "debug_dir", ".")                  # where to write debug images

        reward = 0.0
        reward += 0.5
        collision_detected = False
        offroad = False

        # --- execute action (ADB) ---
        # adjust durations/coords to your liking
        if action == 0:        #  gas
            reward += 1.0
            adb_hold(1400, 800, 1000)
        elif action == 1:      # straight / no-op
            pass
        elif action == 2:      # left
            adb_hold(200, 800, 1000)
        elif action == 3:      # right
            adb_hold(400, 700, 500)

            

        # --- grab frame (raw) and build observation ---
        raw_frame = self.get_latest_frame()
        if raw_frame is None or raw_frame.size == 0:
            # fallback blank frame (still must return obs)
            raw_frame = np.zeros((900, 1600, 3), dtype=np.uint8)

        # observation for agent (84x84 grayscale)
        obs = self.process_frame(raw_frame)  # keep your existing process_frame

        # --- player bounding box (fixed) ---
        players_car_coordinates = (700, 575, 900, 675)
        x1, y1, x2, y2 = players_car_coordinates
        # draw for visibility (optional)
        cv2.rectangle(raw_frame, (x1, y1), (x2, y2), (0, 0, 255), 2)

        # -----------------------
        # Off-road detection using side-rectangles (green detection)
        # -----------------------
        # define left and right probe rectangles relative to player's car
        side_margin = 20
        side_width = 80
        left_x1 = max(0, x1 - side_width - side_margin)
        left_x2 = max(0, x1 - side_margin)
        right_x1 = min(raw_frame.shape[1], x2 + side_margin)
        right_x2 = min(raw_frame.shape[1], x2 + side_margin + side_width)
        top_y = y1
        bottom_y = y2

        # extract regions (guard against empty slices)
        left_region = None
        right_region = None
        if left_x2 > left_x1:
            left_region = raw_frame[top_y:bottom_y, left_x1:left_x2]
        if right_x2 > right_x1:
            right_region = raw_frame[top_y:bottom_y, right_x1:right_x2]

        def region_has_green(region, green_fraction_thresh=0.05):
            """Return True if region contains more than green_fraction_thresh of green pixels."""
            if region is None or region.size == 0:
                return False
            hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
            # tweak these HSV ranges to match your grass color
            lower_green = np.array([35, 40, 40])
            upper_green = np.array([85, 255, 255])
            mask = cv2.inRange(hsv, lower_green, upper_green)
            green_px = cv2.countNonZero(mask)
            total_px = region.shape[0] * region.shape[1]
            return (green_px / float(total_px)) > green_fraction_thresh

        if region_has_green(left_region) or region_has_green(right_region):
            offroad = True
            terminated = True

        # reward for being on road
        if not offroad:
            reward += 1.0
        else:
            reward -= 50.0

        # -----------------------
        # Collision detection (YOLO) - only after initial skip frames
        # -----------------------
        if self.frames_since_reset > skip_frames:
            results = self.model(raw_frame, conf=conf_thresh)
            for box in results[0].boxes:
                xyxy = box.xyxy[0].cpu().numpy().astype(int)  # [x1,y1,x2,y2]
                conf = float(box.conf.item())

                # ignore low-confidence / tiny boxes
                w = max(0, xyxy[2] - xyxy[0])
                h = max(0, xyxy[3] - xyxy[1])
                area = w * h
                if conf < conf_thresh or area < min_box_area:
                    continue

                # compute intersection pixels and IoU with player's box
                ix1 = max(x1, xyxy[0])
                iy1 = max(y1, xyxy[1])
                ix2 = min(x2, xyxy[2])
                iy2 = min(y2, xyxy[3])
                inter_w = max(0, ix2 - ix1)
                inter_h = max(0, iy2 - iy1)
                inter_area = inter_w * inter_h

                # compute IoU
                areaA = (x2 - x1) * (y2 - y1)
                areaB = area
                denom = float(areaA + areaB - inter_area) if (areaA + areaB - inter_area) > 0 else 1.0
                iou_val = inter_area / denom

                # ignore detection if it's likely the player's car (high IoU)
                if iou_val > self_iou_thresh:
                    continue

                # if intersection in pixels exceeds threshold -> collision
                if inter_area >= collision_intersection_px:
                    collision_detected = True
                    # save debug image
                    try:
                        import os, datetime
                        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                        os.makedirs(debug_dir, exist_ok=True)
                        dbg_path = os.path.join(debug_dir, f"collision_{ts}.png")
                        vis = raw_frame.copy()
                        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), 2)
                        cv2.rectangle(vis, (xyxy[0], xyxy[1]), (xyxy[2], xyxy[3]), (0, 255, 0), 2)
                        cv2.putText(vis, f"conf={conf:.2f} iou={iou_val:.2f} inter={inter_area}", (10, 30),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
                        cv2.imwrite(dbg_path, vis)
                    except Exception as e:
                        # don't crash if debug save fails
                        print("Debug save failed:", e)
                    break

        # -----------------------
        # finalize: terminated/truncated/info
        # -----------------------
        terminated = bool(collision_detected or offroad)
        truncated = False
        if collision_detected:
            reward -= 50.0
            terminated = True
        
        print(f"REWARD - {reward}")
        info = {}

        # ALWAYS return the 5-tuple (obs, reward, terminated, truncated, info)
        return obs, reward, terminated, truncated, info



    # ----------------------------
    # preprocess frames -> observation
    # ----------------------------
    def process_frame(self, frame):
        """
        Convert raw BGR 1600x900 frame -> grayscale 84x84x1 observation.
        Defensive: if input is empty, return zeros.
        """
        if frame is None or (hasattr(frame, "size") and frame.size == 0):
            return np.zeros(self.observation_space.shape, dtype=np.uint8)
        try:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            resized = cv2.resize(gray, (84, 84), interpolation=cv2.INTER_AREA)
            processed = np.expand_dims(resized, axis=-1).astype(np.uint8)
            return processed
        except Exception as e:
            # fallback
            print(f"[process_frame] error: {e}")
            return np.zeros(self.observation_space.shape, dtype=np.uint8)

    # ----------------------------
    # close
    # ----------------------------
    def close(self):
        self.running = False
        try:
            if self.frame_thread:
                self.frame_thread.join(timeout=1.0)
        except Exception:
            pass
        try:
            if self.adbscreen:
                self.adbscreen.stop_recording = True
        except Exception:
            pass
        cv2.destroyAllWindows()
