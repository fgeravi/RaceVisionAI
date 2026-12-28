"""
RaceVisionAI V0.2
Driver Intelligence Foundation

Independent racing vision and behavior observation.

Features:
- Screen capture
- Moving-object detection
- Temporary object tracking
- Automatic car-number OCR
- Driver names and profiles
- Automatic team-car highlighting
- Observed movement decisions
- Nearby-car interaction recording
- SQLite driver history
- Selected-driver information panel

No simulator telemetry is accessed.
"""

import cv2
import numpy as np
import mss
import pytesseract
import time
import uuid
import re
from collections import Counter, deque

from intelligence.drivers import DriverManager
from intelligence.behavior import BehaviorAnalyzer
from vision.track_geometry import TrackGeometry
from database.decisions import DecisionDatabase


VERSION = "0.2"

MIN_OBJECT_AREA = 90
MAX_TRACK_DISTANCE = 85
MAX_MISSED_FRAMES = 20

OCR_INTERVAL = 15
OCR_MATCH_DISTANCE = 90


# -------------------------------------------------
# TRACKED CAR
# -------------------------------------------------

class TrackedCar:

    def __init__(self, track_id, x, y, box, drivers):

        self.id = track_id

        self.x = x
        self.y = y

        self.vx = 0.0
        self.vy = 0.0

        self.box = box

        self.missed_frames = 0
        self.age = 0

        self.car_number = None

        self.number_votes = Counter()

        self.driver_name = drivers.get_driver_name(
            track_id
        )

        self.identity_source = "PLACEHOLDER"

        self.current_behavior = "UNKNOWN"

        self.history = deque(maxlen=100)

        self.history.append((x, y))

    def update(self, x, y, box):

        self.vx = x - self.x
        self.vy = y - self.y

        self.x = x
        self.y = y

        self.box = box

        self.age += 1
        self.missed_frames = 0

        self.history.append((x, y))

    def assign_number(self, number, drivers, manual=False):

        number = str(number).lstrip("#")

        if not number.isdigit():
            return

        if manual:

            self.car_number = number

        else:

            self.number_votes[number] += 1

            best_number, votes = (
                self.number_votes.most_common(1)[0]
            )

            if votes < 2:
                return

            self.car_number = best_number

        self.driver_name = drivers.get_driver_name(
            self.id,
            self.car_number
        )

        self.identity_source = (
            drivers.get_identity_source(
                self.car_number
            )
        )


# -------------------------------------------------
# OBJECT TRACKER
# -------------------------------------------------

class ObjectTracker:

    def __init__(self, drivers):

        self.drivers = drivers
        self.tracks = {}

        self.next_id = 1

    def update(self, detections):

        candidates = []

        for detection_index, detection in enumerate(detections):

            x, y, box = detection

            for track_id, track in self.tracks.items():

                predicted_x = track.x + track.vx
                predicted_y = track.y + track.vy

                distance = np.hypot(
                    predicted_x - x,
                    predicted_y - y
                )

                if distance < MAX_TRACK_DISTANCE:

                    candidates.append((
                        distance,
                        track_id,
                        detection_index
                    ))

        candidates.sort()

        matched_tracks = set()
        matched_detections = set()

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

        for index, detection in enumerate(detections):

            if index in matched_detections:
                continue

            x, y, box = detection

            self.tracks[self.next_id] = TrackedCar(
                self.next_id,
                x,
                y,
                box,
                self.drivers
            )

            matched_tracks.add(self.next_id)

            self.next_id += 1

        for track_id in list(self.tracks):

            if track_id not in matched_tracks:

                track = self.tracks[track_id]

                track.missed_frames += 1

                if track.missed_frames > MAX_MISSED_FRAMES:

                    del self.tracks[track_id]

        return self.tracks


# -------------------------------------------------
# COMPUTER VISION
# -------------------------------------------------

class VisionEngine:

    def __init__(self):

        self.background = (
            cv2.createBackgroundSubtractorMOG2(
                history=350,
                varThreshold=35,
                detectShadows=False
            )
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

            detections.append((
                x + w / 2,
                y + h / 2,
                (x, y, w, h)
            ))

        return detections


# -------------------------------------------------
# AUTOMATIC NUMBER RECOGNITION
# -------------------------------------------------

class NumberRecognizer:

    def recognize(self, frame, tracks, drivers):

        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        enlarged = cv2.resize(
            gray,
            None,
            fx=2,
            fy=2,
            interpolation=cv2.INTER_CUBIC
        )

        data = pytesseract.image_to_data(
            enlarged,
            config=(
                "--psm 11 "
                "-c tessedit_char_whitelist=0123456789#"
            ),
            output_type=pytesseract.Output.DICT
        )

        for i, raw_text in enumerate(data["text"]):

            text = re.sub(
                r"[^0-9]",
                "",
                raw_text
            )

            if not text:
                continue

            if len(text) > 3:
                continue

            confidence = float(
                data["conf"][i]
            )

            if confidence < 35:
                continue

            label_x = (
                data["left"][i]
                + data["width"][i] / 2
            ) / 2

            label_y = (
                data["top"][i]
                + data["height"][i] / 2
            ) / 2

            closest = None
            closest_distance = OCR_MATCH_DISTANCE

            for track in tracks.values():

                if track.missed_frames > 0:
                    continue

                # Favor labels positioned above the object,
                # but allow some variation in rendering.
                dx = abs(track.x - label_x)
                dy = track.y - label_y

                if dx > 65:
                    continue

                if not (-25 <= dy <= 90):
                    continue

                distance = np.hypot(
                    dx,
                    dy
                )

                if distance < closest_distance:

                    closest = track
                    closest_distance = distance

            if closest:

                closest.assign_number(
                    text,
                    drivers
                )


# -------------------------------------------------
# APPLICATION
# -------------------------------------------------

class RaceVisionAI:

    def __init__(self):

        self.session_id = str(uuid.uuid4())

        self.drivers = DriverManager()

        self.database = DecisionDatabase()

        self.behavior = BehaviorAnalyzer()
        self.geometry = TrackGeometry()

        self.vision = VisionEngine()

        self.tracker = ObjectTracker(
            self.drivers
        )

        self.recognizer = NumberRecognizer()

        self.team_cars = []

        self.selected_id = None

        self.frame_count = 0

        self.last_commit = time.monotonic()
        self.last_observation = 0

        self.interaction_cooldowns = {}

        self.window_name = "RaceVisionAI V0.2"

    def configure(self):

        print()
        print("=" * 45)
        print("           RACEVISION AI")
        print("       DRIVER INTELLIGENCE")
        print("=" * 45)

        response = input(
            "\nEnter team car numbers (24,48,9): "
        )

        self.team_cars = [
            x.strip().lstrip("#")
            for x in response.split(",")
            if x.strip()
        ][:3]

        print()
        print("Team:", self.team_cars)
        print("Automatic number recognition enabled.")
        print("Manual assignment remains available.")
        print()

    def is_team_car(self, track):

        return (
            track.car_number is not None
            and track.car_number in self.team_cars
        )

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

        closest = None
        distance_limit = 50

        for track in self.tracker.tracks.values():

            if track.missed_frames > 0:
                continue

            distance = np.hypot(
                track.x - x,
                track.y - y
            )

            if distance < distance_limit:

                closest = track
                distance_limit = distance

        self.selected_id = (
            closest.id if closest else None
        )

    def assign_team_car(self, index):

        if index >= len(self.team_cars):
            return

        track = self.tracker.tracks.get(
            self.selected_id
        )

        if not track:
            return

        track.assign_number(
            self.team_cars[index],
            self.drivers,
            manual=True
        )

        print(
            f"T{track.id} assigned #{track.car_number}"
        )


    def analyze(self, tracks):

        for track in tracks.values():

            if track.missed_frames > 0:
                continue

            if track.age < 4:
                continue

            decision = self.geometry.analyze_track(track)

            if decision is None:
                track.current_behavior = "OFF_TRACK_OR_UNKNOWN"
                continue

            if decision == "OBSERVING":
                continue

            track.current_behavior = decision

            if self.behavior.should_record(
                track.id,
                decision
            ):

                self.database.save_decision(
                    self.session_id,
                    track,
                    decision
                )

                self.behavior.record_count(
                    track.id,
                    decision
                )

    def record(self, tracks):

        now = time.monotonic()

        if now - self.last_observation < 0.25:
            return

        self.last_observation = now

        for track in tracks.values():

            if track.missed_frames > 0:
                continue

            self.database.save_driver(
                self.session_id,
                track,
                self.is_team_car(track)
            )

            self.database.save_observation(
                self.session_id,
                track
            )

    def draw(self, frame, tracks, fps):

        display = frame.copy()

        height, width = display.shape[:2]

        for track in tracks.values():

            if track.missed_frames > 0:
                continue

            x, y, w, h = track.box

            color = (0, 255, 0)

            if self.is_team_car(track):
                color = (0, 0, 255)

            if track.id == self.selected_id:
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

        # Main status panel.
        cv2.rectangle(
            display,
            (5, 5),
            (min(355, width - 1), 110),
            (20, 20, 20),
            -1
        )

        active = [
            t for t in tracks.values()
            if t.missed_frames == 0
        ]

        identified = sum(
            t.car_number is not None
            for t in active
        )

        team_found = sum(
            self.is_team_car(t)
            for t in active
        )

        info = [
            f"RACEVISION AI V{VERSION}",
            f"Objects: {len(active)} | IDs: {identified}",
            f"Team cars visible: {team_found}",
            f"FPS: {fps:.1f}",
            "Click: select | 1-3: assign | Q: quit"
        ]

        for index, line in enumerate(info):

            cv2.putText(
                display,
                line,
                (15, 25 + index * 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.43,
                (255, 255, 255),
                1
            )

        # Selected driver information.
        selected = tracks.get(
            self.selected_id
        )

        if selected:

            panel_width = min(335, width)
            left = width - panel_width

            panel_height = min(320, height)

            cv2.rectangle(
                display,
                (left, 115),
                (width - 1, min(height - 1, 115 + panel_height)),
                (25, 25, 25),
                -1
            )

            decisions = (
                self.database.get_decisions(
                    self.session_id,
                    selected.id,
                    limit=6
                )
            )

            lines = [
                "DRIVER INTELLIGENCE",
                f"Track: T{selected.id}",
                f"Car: #{selected.car_number or '?'}",
                f"Name: {selected.driver_name}",
                f"Identity: {selected.identity_source}",
                f"Team: {'YES' if self.is_team_car(selected) else 'NO'}",
                f"Behavior: {selected.current_behavior}",
                f"Sector: {getattr(selected, 'track_sector', 'UNKNOWN')}",
                f"Lane: {getattr(selected, 'racing_lane', 'UNKNOWN')}",
                f"Lane pos: {getattr(selected, 'lane_position', 0.0):.2f}",
                f"Lap progress: {getattr(selected, 'track_progress', 0.0)*100:.1f}%",
                f"Decisions: {self.database.get_decision_count(self.session_id, selected.id)}",
                "",
                "RECENT OBSERVATIONS:"
            ]

            for decision, timestamp in decisions:

                lines.append(
                    f"{timestamp[11:19]} {decision}"
                )

            for index, line in enumerate(lines):

                py = 135 + index * 20

                if py >= height - 5:
                    break

                cv2.putText(
                    display,
                    line,
                    (left + 10, py),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.40,
                    (255, 255, 255),
                    1
                )

        return display

    def run(self):

        self.configure()

        with mss.mss() as capture:

            monitor = capture.monitors[1]

            screenshot = np.array(
                capture.grab(monitor)
            )

            screenshot = cv2.cvtColor(
                screenshot,
                cv2.COLOR_BGRA2BGR
            )

            print("Select the racing area.")
            print("Press ENTER when finished.")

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
                print("No region selected.")
                return

            # Calibrate the visible racetrack.
            # This uses pixels only, never simulator data.

            racing_image = screenshot[y:y+h, x:x+w].copy()

            if not self.geometry.calibrate(racing_image):
                print("Track calibration cancelled.")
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

            last_frame = time.monotonic()

            print()
            print("RaceVisionAI V0.2 running.")
            print("Press Q to quit.")
            print()

            while True:

                screenshot = np.array(
                    capture.grab(region)
                )

                frame = cv2.cvtColor(
                    screenshot,
                    cv2.COLOR_BGRA2BGR
                )

                detections = self.vision.detect(
                    frame
                )

                tracks = self.tracker.update(
                    detections
                )

                # Automatic number recognition.
                if self.frame_count % OCR_INTERVAL == 0:

                    self.recognizer.recognize(
                        frame,
                        tracks,
                        self.drivers
                    )

                # Driver behavior observations.
                self.analyze(tracks)

                # Save driver positions and identities.
                self.record(tracks)

                now = time.monotonic()

                fps = 1.0 / max(
                    now - last_frame,
                    0.0001
                )

                last_frame = now

                if now - self.last_commit >= 1:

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

                    self.assign_team_car(
                        key - ord("1")
                    )

                self.frame_count += 1

        print("RaceVisionAI stopped.")

    def close(self):

        self.database.close()
        cv2.destroyAllWindows()


# -------------------------------------------------
# ENTRY POINT
# -------------------------------------------------

if __name__ == "__main__":

    app = RaceVisionAI()

    try:
        app.run()

    finally:
        app.close()
