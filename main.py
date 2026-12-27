"""
RaceVisionAI V0.1

Independent visual tracking of racing activity.

Features:
- Live screen capture
- Motion-based object detection
- Temporary object tracking IDs
- Team car configuration
- Click-to-select objects
- Manual car number assignment
- SQLite observation storage

No simulator telemetry is accessed.
"""

import cv2
import numpy as np
import mss
import sqlite3
import time
from datetime import datetime
from pathlib import Path


# -----------------------------------
# CONFIGURATION
# -----------------------------------

VERSION = "0.1"

MIN_OBJECT_AREA = 90
MAX_TRACK_DISTANCE = 85
MAX_MISSED_FRAMES = 20

DATABASE_PATH = Path("database/observations.sqlite3")


# -----------------------------------
# DATABASE
# -----------------------------------

class ObservationDatabase:

    def __init__(self):

        DATABASE_PATH.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        self.connection = sqlite3.connect(
            DATABASE_PATH
        )

        self.connection.execute("""
            CREATE TABLE IF NOT EXISTS observations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT,
                track_id INTEGER,
                car_number TEXT,
                x REAL,
                y REAL,
                velocity_x REAL,
                velocity_y REAL
            )
        """)

        self.connection.commit()

    def record(self, track):

        self.connection.execute(
            """
            INSERT INTO observations
            (
                timestamp,
                track_id,
                car_number,
                x,
                y,
                velocity_x,
                velocity_y
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                datetime.now().isoformat(),
                track.id,
                track.car_number,
                track.x,
                track.y,
                track.vx,
                track.vy
            )
        )

    def commit(self):
        self.connection.commit()

    def close(self):
        self.connection.commit()
        self.connection.close()


# -----------------------------------
# TRACKED OBJECT
# -----------------------------------

class TrackedObject:

    def __init__(self, track_id, x, y, box):

        self.id = track_id

        self.x = x
        self.y = y

        self.vx = 0
        self.vy = 0

        self.box = box

        self.car_number = None

        self.missed_frames = 0
        self.age = 0

    def update(self, x, y, box):

        self.vx = x - self.x
        self.vy = y - self.y

        self.x = x
        self.y = y

        self.box = box

        self.missed_frames = 0
        self.age += 1


# -----------------------------------
# OBJECT TRACKER
# -----------------------------------

class ObjectTracker:

    def __init__(self):

        self.tracks = {}
        self.next_id = 1

    def update(self, detections):

        available_ids = set(self.tracks.keys())

        # Build candidate track-detection matches.
        candidates = []

        for detection_index, detection in enumerate(detections):

            x, y, box = detection

            for track_id in available_ids:

                track = self.tracks[track_id]

                distance = np.hypot(
                    track.x - x,
                    track.y - y
                )

                if distance < MAX_TRACK_DISTANCE:

                    candidates.append(
                        (distance, track_id, detection_index)
                    )

        candidates.sort(key=lambda item: item[0])

        matched_tracks = set()
        matched_detections = set()

        # Greedy one-to-one matching.
        for distance, track_id, detection_index in candidates:

            if track_id in matched_tracks:
                continue

            if detection_index in matched_detections:
                continue

            x, y, box = detections[detection_index]

            self.tracks[track_id].update(
                x, y, box
            )

            matched_tracks.add(track_id)
            matched_detections.add(detection_index)

        # Register unmatched detections.
        for index, detection in enumerate(detections):

            if index in matched_detections:
                continue

            x, y, box = detection

            self.tracks[self.next_id] = TrackedObject(
                self.next_id,
                x,
                y,
                box
            )

            matched_tracks.add(self.next_id)
            self.next_id += 1

        # Age unmatched tracks.
        for track_id in list(self.tracks.keys()):

            if track_id not in matched_tracks:

                self.tracks[track_id].missed_frames += 1

                if (
                    self.tracks[track_id].missed_frames
                    > MAX_MISSED_FRAMES
                ):

                    del self.tracks[track_id]

        return self.tracks


# -----------------------------------
# COMPUTER VISION
# -----------------------------------

class VisionEngine:

    def __init__(self):

        self.background = cv2.createBackgroundSubtractorMOG2(
            history=350,
            varThreshold=35,
            detectShadows=False
        )

        self.kernel = np.ones(
            (3, 3),
            np.uint8
        )

    def detect(self, frame):

        mask = self.background.apply(frame)

        mask = cv2.morphologyEx(
            mask,
            cv2.MORPH_OPEN,
            self.kernel
        )

        mask = cv2.morphologyEx(
            mask,
            cv2.MORPH_CLOSE,
            self.kernel,
            iterations=2
        )

        contours, _ = cv2.findContours(
            mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        detections = []

        for contour in contours:

            area = cv2.contourArea(contour)

            if area < MIN_OBJECT_AREA:
                continue

            x, y, w, h = cv2.boundingRect(contour)

            center_x = x + w / 2
            center_y = y + h / 2

            detections.append(
                (
                    center_x,
                    center_y,
                    (x, y, w, h)
                )
            )

        return detections


# -----------------------------------
# RACEVISION AI APPLICATION
# -----------------------------------

class RaceVisionAI:

    def __init__(self):

        self.database = ObservationDatabase()

        self.vision = VisionEngine()

        self.tracker = ObjectTracker()

        self.selected_id = None

        self.team_cars = []

        self.frame_count = 0

        self.last_commit = time.monotonic()

        self.window_name = "RaceVisionAI"

    def configure_team(self):

        print()
        print("=" * 45)
        print("            RACEVISION AI")
        print("       Computer Vision V0.1")
        print("=" * 45)

        user_input = input(
            "\nEnter team car numbers (example 24,48,9): "
        )

        self.team_cars = [
            car.strip().lstrip("#")
            for car in user_input.split(",")
            if car.strip()
        ][:3]

        print()
        print("Team cars:", self.team_cars)
        print()

    def mouse_callback(
        self,
        event,
        x,
        y,
        flags,
        userdata
    ):

        if event != cv2.EVENT_LBUTTONDOWN:
            return

        closest_id = None
        closest_distance = 50

        for track_id, track in self.tracker.tracks.items():

            if track.missed_frames > 0:
                continue

            distance = np.hypot(
                track.x - x,
                track.y - y
            )

            if distance < closest_distance:

                closest_distance = distance
                closest_id = track_id

        self.selected_id = closest_id

        if closest_id is not None:

            print(
                f"Selected track T{closest_id}"
            )

    def assign_team_car(self, index):

        if self.selected_id is None:
            return

        if index >= len(self.team_cars):
            return

        track = self.tracker.tracks.get(
            self.selected_id
        )

        if track is None:
            return

        car_number = self.team_cars[index]

        track.car_number = car_number

        print(
            f"Assigned T{track.id} to car #{car_number}"
        )

    def draw(self, frame, tracks, fps):

        display = frame.copy()

        for track_id, track in tracks.items():

            if track.missed_frames > 0:
                continue

            x, y, w, h = track.box

            color = (0, 255, 0)

            if track.car_number in self.team_cars:
                color = (0, 0, 255)

            if track_id == self.selected_id:
                color = (0, 255, 255)

            cv2.rectangle(
                display,
                (x, y),
                (x + w, y + h),
                color,
                2
            )

            label = f"T{track.id}"

            if track.car_number:
                label += f" #{track.car_number}"

            cv2.putText(
                display,
                label,
                (x, max(15, y - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                1
            )

            cv2.circle(
                display,
                (
                    int(track.x),
                    int(track.y)
                ),
                3,
                color,
                -1
            )

        # Main information overlay.
        cv2.rectangle(
            display,
            (5, 5),
            (360, 105),
            (20, 20, 20),
            -1
        )

        cv2.putText(
            display,
            f"RACEVISION AI V{VERSION}",
            (15, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2
        )

        active_count = sum(
            track.missed_frames == 0
            for track in tracks.values()
        )

        cv2.putText(
            display,
            f"Tracked Objects: {active_count}",
            (15, 52),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            1
        )

        cv2.putText(
            display,
            f"FPS: {fps:.1f}",
            (15, 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1
        )

        cv2.putText(
            display,
            "Click: select | 1-3: assign | Q: quit",
            (15, 96),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (255, 255, 255),
            1
        )

        # Selected object information.
        selected = tracks.get(
            self.selected_id
        )

        if selected is not None:

            height, width = display.shape[:2]

            panel_width = min(285, width)
            panel_left = width - panel_width

            cv2.rectangle(
                display,
                (panel_left, 5),
                (width - 5, 145),
                (30, 30, 30),
                -1
            )

            lines = [
                f"SELECTED: T{selected.id}",
                f"Car: #{selected.car_number or 'Unknown'}",
                f"X: {selected.x:.1f}",
                f"Y: {selected.y:.1f}",
                f"VX: {selected.vx:.2f} px/frame",
                f"VY: {selected.vy:.2f} px/frame"
            ]

            for index, line in enumerate(lines):

                cv2.putText(
                    display,
                    line,
                    (panel_left + 10, 25 + index * 21),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (255, 255, 255),
                    1
                )

        return display

    def run(self):

        self.configure_team()

        with mss.mss() as capture:

            monitor = capture.monitors[1]

            print("Capturing primary display.")
            print("Select the simulator racing area.")
            print("Press ENTER after selecting the region.")
            print()

            screenshot = np.array(
                capture.grab(monitor)
            )

            screenshot = cv2.cvtColor(
                screenshot,
                cv2.COLOR_BGRA2BGR
            )

            roi = cv2.selectROI(
                "Select Racing Area",
                screenshot,
                showCrosshair=True,
                fromCenter=False
            )

            cv2.destroyWindow(
                "Select Racing Area"
            )

            x, y, w, h = map(int, roi)

            if w <= 0 or h <= 0:

                print("No capture region selected.")
                return

            region = {
                "left": monitor["left"] + x,
                "top": monitor["top"] + y,
                "width": w,
                "height": h
            }

            cv2.namedWindow(
                self.window_name,
                cv2.WINDOW_NORMAL
            )

            cv2.setMouseCallback(
                self.window_name,
                self.mouse_callback
            )

            print()
            print("RaceVisionAI tracking started.")
            print("Press Q to quit.")
            print()

            last_frame_time = time.monotonic()

            while True:

                screenshot = np.array(
                    capture.grab(region)
                )

                frame = cv2.cvtColor(
                    screenshot,
                    cv2.COLOR_BGRA2BGR
                )

                detections = self.vision.detect(frame)

                tracks = self.tracker.update(
                    detections
                )

                now = time.monotonic()

                elapsed = max(
                    now - last_frame_time,
                    0.0001
                )

                fps = 1.0 / elapsed
                last_frame_time = now

                # Record visible tracks.
                for track in tracks.values():

                    if track.missed_frames == 0:
                        self.database.record(track)

                # Periodic database commit.
                if now - self.last_commit >= 1.0:

                    self.database.commit()
                    self.last_commit = now

                display = self.draw(
                    frame,
                    tracks,
                    fps
                )

                cv2.imshow(
                    self.window_name,
                    display
                )

                key = cv2.waitKey(1) & 0xFF

                if key == ord("q"):
                    break

                if key in (
                    ord("1"),
                    ord("2"),
                    ord("3")
                ):

                    index = key - ord("1")
                    self.assign_team_car(index)

                self.frame_count += 1

        self.database.close()

        cv2.destroyAllWindows()

        print()
        print("RaceVisionAI stopped.")
        print("Observations saved to:")
        print(DATABASE_PATH)


# -----------------------------------
# ENTRY POINT
# -----------------------------------

if __name__ == "__main__":

    application = RaceVisionAI()

    try:
        application.run()

    finally:
        application.database.close()
        cv2.destroyAllWindows()
