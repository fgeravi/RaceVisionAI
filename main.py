"""
RaceVisionAI V0.4
Visual Tracking and Manual Lane Calibration

Features:
- Independent screen capture
- Moving-object detection
- Full NASCAR roster support
- Persistent OCR-confirmed identities
- Protected manual identities
- Duplicate number protection
- More conservative object tracking
- Basic overlap/occlusion handling
- Manual three-lane calibration
- Lane overlay toggle (L)
- Pit entry and exit detection
- SQLite decision history
- External information dashboard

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

from intelligence.nascar_roster import (
    get_driver_name,
    normalize_number,
    valid_car_number
)

from vision.track_geometry import TrackGeometry
from vision.pit_lane import PitLaneDetector
from interface.dashboard import RaceDashboard
from database.decisions import DecisionDatabase


# ============================================================
# CONFIGURATION
# ============================================================

VERSION = "0.4"

MIN_OBJECT_AREA = 90
MAX_TRACK_DISTANCE = 65
MAX_MISSED_FRAMES = 30

OCR_INTERVAL = 10
OCR_MATCH_DISTANCE = 45
OCR_MIN_CONFIDENCE = 40
OCR_CONFIRMATION_VOTES = 3

# Reject unusually large moving-object detections.
# These are often merged cars or interface changes.

MAX_OBJECT_WIDTH = 85
MAX_OBJECT_HEIGHT = 85

# Do not record movements when tracking is uncertain.

MIN_STABLE_FRAMES = 5


# ============================================================
# TRACKED CAR
# ============================================================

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
        self.stable_frames = 0

        self.car_number = None
        self.number_votes = Counter()

        self.driver_name = drivers.get_driver_name(
            track_id
        )

        self.identity_source = "PLACEHOLDER"
        self.identity_confirmed = False

        self.current_behavior = "UNKNOWN"
        self.tracking_status = "NEW"

        self.history = deque(maxlen=100)
        self.history.append((x, y))

    def update(self, x, y, box):

        dx = x - self.x
        dy = y - self.y

        movement = np.hypot(dx, dy)

        # Reject sudden jumps that could indicate
        # a detection switching to another car.

        if movement > MAX_TRACK_DISTANCE:
            return False

        self.vx = dx
        self.vy = dy

        self.x = x
        self.y = y

        self.box = box

        self.age += 1
        self.missed_frames = 0
        self.stable_frames += 1

        self.tracking_status = "TRACKING"

        self.history.append((x, y))

        return True

    def mark_missing(self):

        self.missed_frames += 1
        self.stable_frames = 0

        self.tracking_status = "OCCLUDED"

    def assign_number(self, number, drivers, manual=False):

        number = normalize_number(number)

        if number is None:
            return False

        if not valid_car_number(number):
            return False

        if manual:

            self.car_number = number
            self.driver_name = get_driver_name(number)
            self.identity_source = "MANUAL"
            self.identity_confirmed = True

            self.number_votes.clear()

            print(
                f"[MANUAL] T{self.id} "
                f"#{number} {self.driver_name}"
            )

            return True

        if self.identity_confirmed:
            return False

        self.number_votes[number] += 1

        best_number, votes = (
            self.number_votes.most_common(1)[0]
        )

        if votes < OCR_CONFIRMATION_VOTES:
            return False

        self.car_number = best_number
        self.driver_name = get_driver_name(best_number)

        self.identity_source = "OCR_CONFIRMED"
        self.identity_confirmed = True

        print(
            f"[OCR] T{self.id} "
            f"#{best_number} {self.driver_name}"
        )

        return True


# ============================================================
# OBJECT TRACKER
# ============================================================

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

                # Constant-velocity prediction.
                # Dampen velocity when temporarily missing.

                damping = 0.7 ** track.missed_frames

                predicted_x = (
                    track.x + track.vx * damping
                )

                predicted_y = (
                    track.y + track.vy * damping
                )

                distance = np.hypot(
                    predicted_x - x,
                    predicted_y - y
                )

                if distance >= MAX_TRACK_DISTANCE:
                    continue

                # Penalize large jumps from actual position.

                actual_distance = np.hypot(
                    track.x - x,
                    track.y - y
                )

                score = (
                    distance
                    + 0.2 * actual_distance
                )

                candidates.append((
                    score,
                    track_id,
                    detection_index
                ))

        candidates.sort()

        matched_tracks = set()
        matched_detections = set()

        for score, track_id, detection_index in candidates:

            if track_id in matched_tracks:
                continue

            if detection_index in matched_detections:
                continue

            x, y, box = detections[detection_index]

            if self.tracks[track_id].update(x, y, box):

                matched_tracks.add(track_id)
                matched_detections.add(detection_index)

        # Add newly detected objects.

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

        # Keep temporarily missing tracks alive.

        for track_id in list(self.tracks):

            if track_id not in matched_tracks:

                track = self.tracks[track_id]
                track.mark_missing()

                if track.missed_frames > MAX_MISSED_FRAMES:

                    del self.tracks[track_id]

        return self.tracks

    def number_in_use(self, number, exclude_id=None):

        number = normalize_number(number)

        for track in self.tracks.values():

            if track.id == exclude_id:
                continue

            if track.car_number == number:
                return True

        return False


# ============================================================
# COMPUTER VISION
# ============================================================

class VisionEngine:

    def __init__(self):

        self.background = cv2.createBackgroundSubtractorMOG2(
            history=250,
            varThreshold=30,
            detectShadows=False
        )

        self.kernel = np.ones((3, 3), np.uint8)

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

            # Large blobs frequently correspond to
            # multiple cars merging into one detection.

            if (
                w > MAX_OBJECT_WIDTH
                or h > MAX_OBJECT_HEIGHT
            ):
                continue

            detections.append((
                x + w / 2,
                y + h / 2,
                (x, y, w, h)
            ))

        return detections


# ============================================================
# NUMBER RECOGNITION
# ============================================================

class NumberRecognizer:

    def recognize(self, frame, tracks, drivers, tracker):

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

        candidates = []

        for i, raw_text in enumerate(data["text"]):

            text = re.sub(r"[^0-9]", "", raw_text)

            if not text or len(text) > 3:
                continue

            number = normalize_number(text)

            if not valid_car_number(number):
                continue

            try:
                confidence = float(data["conf"][i])
            except (ValueError, TypeError):
                continue

            if confidence < OCR_MIN_CONFIDENCE:
                continue

            label_x = (
                data["left"][i] + data["width"][i] / 2
            ) / 2

            label_y = (
                data["top"][i] + data["height"][i] / 2
            ) / 2

            for track in tracks.values():

                if track.missed_frames > 0:
                    continue

                if track.identity_confirmed:
                    continue

                dx = abs(track.x - label_x)
                dy = abs(track.y - label_y)

                if dx > OCR_MATCH_DISTANCE:
                    continue

                if dy > OCR_MATCH_DISTANCE:
                    continue

                distance = np.hypot(dx, dy)

                candidates.append((
                    distance,
                    track.id,
                    number
                ))

        candidates.sort()

        used_tracks = set()
        used_numbers = set()

        for distance, track_id, number in candidates:

            if track_id in used_tracks:
                continue

            if number in used_numbers:
                continue

            track = tracks.get(track_id)

            if track is None:
                continue

            if tracker.number_in_use(
                number,
                exclude_id=track.id
            ):
                continue

            track.assign_number(
                number,
                drivers
            )

            used_tracks.add(track_id)
            used_numbers.add(number)


# ============================================================
# APPLICATION
# ============================================================

class RaceVisionAI:

    def __init__(self):

        self.session_id = str(uuid.uuid4())

        self.drivers = DriverManager()
        self.database = DecisionDatabase()
        self.behavior = BehaviorAnalyzer()

        self.geometry = TrackGeometry()
        self.pit_detector = PitLaneDetector()

        self.dashboard = RaceDashboard()
        self.vision = VisionEngine()

        self.tracker = ObjectTracker(self.drivers)
        self.recognizer = NumberRecognizer()

        self.team_cars = []
        self.selected_id = None

        self.frame_count = 0

        self.last_commit = time.monotonic()
        self.last_observation = 0

        self.window_name = "RaceVisionAI V0.4"

    # ========================================================
    # SESSION CONFIGURATION
    # ========================================================

    def configure(self):

        print()
        print("=" * 50)
        print("RACEVISION AI V0.4")
        print("ENHANCED VISUAL TRACKING")
        print("=" * 50)

        response = input(
            "\nEnter team car numbers (11,23,45): "
        )

        self.team_cars = []

        for raw in response.split(","):

            number = normalize_number(raw)

            if (
                number is None
                or not valid_car_number(number)
            ):
                continue

            if number not in self.team_cars:
                self.team_cars.append(number)

            if len(self.team_cars) == 3:
                break

        print()
        print("Team cars:", self.team_cars)
        print("No simulator telemetry accessed.")
        print()
        print("Controls:")
        print("Click: Select car")
        print("1/2/3: Assign team car")
        print("L: Toggle lane overlay")
        print("Q: Quit")
        print()

    def is_team_car(self, track):

        return (
            track.car_number is not None
            and track.car_number in self.team_cars
        )

    # ========================================================
    # MOUSE SELECTION
    # ========================================================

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
        best_distance = 50

        for track in self.tracker.tracks.values():

            if track.missed_frames > 0:
                continue

            distance = np.hypot(
                track.x - x,
                track.y - y
            )

            if distance < best_distance:

                closest = track
                best_distance = distance

        self.selected_id = (
            closest.id if closest else None
        )

    # ========================================================
    # MANUAL TEAM ASSIGNMENT
    # ========================================================

    def assign_team_car(self, index):

        if index >= len(self.team_cars):
            return

        track = self.tracker.tracks.get(
            self.selected_id
        )

        if track is None:
            return

        number = self.team_cars[index]

        if self.tracker.number_in_use(
            number,
            exclude_id=track.id
        ):

            print(
                f"#{number} already assigned."
            )
            return

        track.assign_number(
            number,
            self.drivers,
            manual=True
        )

    # ========================================================
    # ANALYZE DRIVER BEHAVIOR
    # ========================================================

    def analyze(self, tracks):

        for track in tracks.values():

            if track.missed_frames > 0:
                continue

            if track.stable_frames < MIN_STABLE_FRAMES:
                continue

            pit_event = self.pit_detector.update(track)

            if pit_event:

                self.database.save_decision(
                    self.session_id,
                    track,
                    pit_event
                )

                self.behavior.record_count(
                    track.id,
                    pit_event
                )

                print(
                    f"[PIT] T{track.id} "
                    f"#{track.car_number or '?'} "
                    f"{pit_event}"
                )

            pit_status = self.pit_detector.get_status(
                track.id
            )

            if pit_status == "PIT_LANE":

                track.current_behavior = (
                    pit_event or "PIT_LANE"
                )

                self.geometry.reset_track(track.id)
                continue

            if pit_event == "PIT_LANE_EXITED":

                track.current_behavior = pit_event
                self.geometry.reset_track(track.id)
                continue

            decision = self.geometry.analyze_track(track)

            if decision is None:
                track.current_behavior = "UNKNOWN"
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

    # ========================================================
    # DATABASE OBSERVATIONS
    # ========================================================

    def record(self, tracks):

        now = time.monotonic()

        if now - self.last_observation < 0.25:
            return

        self.last_observation = now

        for track in tracks.values():

            if track.missed_frames > 0:
                continue

            if track.stable_frames < MIN_STABLE_FRAMES:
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

    # ========================================================
    # DRAW DASHBOARD
    # ========================================================

    def draw(self, frame, tracks, fps):

        # Apply calibrated lane overlay.

        display = self.geometry.draw_overlay(frame)

        height, width = display.shape[:2]

        for track in tracks.values():

            if track.missed_frames > 0:
                continue

            x, y, w, h = track.box

            color = (0, 255, 0)

            if track.tracking_status == "OCCLUDED":
                color = (0, 140, 255)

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

        selected = tracks.get(self.selected_id)

        panel = self.dashboard.render(
            height,
            tracks,
            self.team_cars,
            selected,
            self.pit_detector,
            self.database,
            self.session_id,
            fps
        )

        return np.hstack((display, panel))

    # ========================================================
    # MAIN APPLICATION
    # ========================================================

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

            cv2.destroyWindow("Select Racing Area")

            x, y, w, h = map(int, roi)

            if w <= 0 or h <= 0:
                print("No region selected.")
                return

            racing_image = screenshot[
                y:y+h, x:x+w
            ].copy()

            if not self.geometry.calibrate(racing_image):
                return

            if not self.pit_detector.calibrate(racing_image):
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
            print("RaceVisionAI V0.4 running.")
            print("Press L to toggle lane overlay.")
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

                detections = self.vision.detect(frame)

                tracks = self.tracker.update(detections)

                # OCR every 10 frames.

                if self.frame_count % OCR_INTERVAL == 0:

                    self.recognizer.recognize(
                        frame,
                        tracks,
                        self.drivers,
                        self.tracker
                    )

                self.analyze(tracks)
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

                if key == ord("l"):
                    self.geometry.toggle_overlay()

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

    # ========================================================
    # CLOSE
    # ========================================================

    def close(self):

        self.database.close()
        cv2.destroyAllWindows()


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    app = RaceVisionAI()

    try:
        app.run()

    finally:
        app.close()