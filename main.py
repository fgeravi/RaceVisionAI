"""
RaceVisionAI V0.6.1
OCR Recovery and Advanced Vehicle Tracking

Features:
- Independent screen capture
- Moving-object detection
- Full NASCAR Cup Series roster
- Appearance-assisted vehicle tracking
- Velocity-based motion prediction
- Bounding-box consistency checks
- Ambiguous overlap detection
- Conservative vehicle reacquisition
- Persistent NASCAR identities
- Protected manual identification
- Duplicate-number protection
- Improved per-vehicle OCR
- Multiple OCR preprocessing methods
- Background OCR processing
- Faster initial driver identification
- Tracking confidence and recovery
- Uncertain-decision suppression
- 16-point oval lane calibration
- Lane overlay toggle
- Pit entry and exit detection
- SQLite observations and decisions
- External information dashboard
- OCR debugging and statistics

IMPORTANT:

RaceVisionAI observes captured video frames only.

It does not read simulator telemetry.

Driver identities are determined through visual OCR
or explicit manual identification.

Tracking confidence is a heuristic, not a calibrated
probability of correct vehicle identity.
"""

import cv2
import numpy as np
import mss
import pytesseract
import time
import uuid
import re
import math

from pathlib import Path

# ============================================================
# TRACKING CLEANUP V0.7.2
# ============================================================

TRACKING_CLEANUP_V072 = True

# How long to visually display a missing car.
GHOST_DISPLAY_FRAMES = 10

# Maximum gap for automatic track reconnection.
REACQUIRE_MAX_MISSED_FRAMES = 6

# Maximum distance for uncertain reassociation.
REACQUIRE_MAX_DISTANCE = 32.0

# Reject large appearance changes after loss.
REACQUIRE_APPEARANCE_FACTOR = 0.65

# Reject large bounding-box size changes.
REACQUIRE_MAX_SIZE_RATIO = 1.65

# Keep missing identities briefly without
# continuing to show their rectangles.
CLEANUP_IDENTIFIED_HOLD = 45

CLEANUP_UNKNOWN_HOLD = 8

from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor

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
# VERSION
# ============================================================

VERSION = "0.6.2"


# ============================================================
# DETECTION CONFIGURATION
# ============================================================

MIN_OBJECT_AREA = 75

MAX_OBJECT_WIDTH = 85
MAX_OBJECT_HEIGHT = 85

MAX_TRACK_DISTANCE = 65
MAX_MISSED_FRAMES = 35


# PERSISTENT_TRACKING_V063

# Identified vehicles survive longer detection gaps.
IDENTIFIED_HOLD_FRAMES = 240

# Unknown objects expire much sooner.
UNKNOWN_HOLD_FRAMES = 30

# Show temporary estimated positions.
SHOW_PREDICTED_TRACKS = True


MIN_STABLE_FRAMES = 6


# ============================================================
# TRACKING CONFIDENCE
# ============================================================

MIN_RECORD_CONFIDENCE = 0.75

MATCH_CONFIDENCE_GAIN = 0.07
MISSING_CONFIDENCE_LOSS = 0.12

RECOVERY_CONFIDENCE = 0.55

TRACK_CONFIRM_FRAMES = 4

UNCERTAIN_RECOVERY_FRAMES = 8


# ============================================================
# APPEARANCE MATCHING
# ============================================================

APPEARANCE_WEIGHT = 25.0
SIZE_WEIGHT = 12.0
DISTANCE_WEIGHT = 1.0

MAX_APPEARANCE_DISTANCE = 0.65

APPEARANCE_UPDATE_RATE = 0.12

MATCH_AMBIGUITY_MARGIN = 7.0


# ============================================================
# OCR CONFIGURATION
# ============================================================

# OCR can begin before a track becomes eligible
# for decision recording.

OCR_MIN_STABLE_FRAMES = 3

# Run OCR when the worker is available, subject
# to this minimum time between submissions.

OCR_INTERVAL_SECONDS = 0.20

OCR_MIN_TESSERACT_CONFIDENCE = 35

OCR_CONFIRMATION_VOTES = 3

# Additional pixels around detected vehicles.

OCR_CROP_PADDING = 18

# Limit the number of crops processed in one batch.
# Smaller batches help prevent long OCR delays.

OCR_MAX_TRACKS_PER_SCAN = 6

# Reject results from old frames.

OCR_MAX_RESULT_AGE = 1.5

OCR_RESULT_MAX_DISTANCE = 100

# A confirmed OCR identity requires enough
# support relative to competing OCR candidates.

OCR_VOTE_MARGIN = 2

# Diagnostic reporting interval.

DEBUG_INTERVAL_SECONDS = 5.0


# ============================================================
# UTILITY FUNCTIONS
# ============================================================

def clamp(value, minimum, maximum):

    return max(
        minimum,
        min(maximum, value)
    )


def distance_between(a, b):

    return math.hypot(
        a[0] - b[0],
        a[1] - b[1]
    )


def box_area(box):

    return max(
        1,
        box[2] * box[3]
    )


def box_iou(box_a, box_b):

    ax, ay, aw, ah = box_a
    bx, by, bw, bh = box_b

    left = max(ax, bx)
    top = max(ay, by)

    right = min(
        ax + aw,
        bx + bw
    )

    bottom = min(
        ay + ah,
        by + bh
    )

    intersection = (
        max(0, right - left)
        * max(0, bottom - top)
    )

    union = (
        box_area(box_a)
        + box_area(box_b)
        - intersection
    )

    if union <= 0:
        return 0.0

    return intersection / union


# ============================================================
# APPEARANCE EXTRACTION
# ============================================================

def extract_appearance(frame, box):

    x, y, w, h = box

    height, width = frame.shape[:2]

    x1 = max(0, int(x))
    y1 = max(0, int(y))

    x2 = min(width, int(x + w))
    y2 = min(height, int(y + h))

    if x2 <= x1 or y2 <= y1:
        return None

    crop = frame[y1:y2, x1:x2]

    if crop.size == 0:
        return None

    hsv = cv2.cvtColor(
        crop,
        cv2.COLOR_BGR2HSV
    )

    mask = cv2.inRange(
        hsv,
        np.array([0, 40, 45]),
        np.array([179, 255, 255])
    )

    if cv2.countNonZero(mask) < 5:
        mask = None

    hist = cv2.calcHist(
        [hsv],
        [0, 1],
        mask,
        [16, 8],
        [0, 180, 0, 256]
    )

    cv2.normalize(
        hist,
        hist,
        alpha=1.0,
        norm_type=cv2.NORM_L1
    )

    return hist.flatten().astype(
        np.float32
    )


def appearance_distance(hist_a, hist_b):

    if hist_a is None or hist_b is None:
        return 0.35

    score = cv2.compareHist(
        hist_a.astype(np.float32),
        hist_b.astype(np.float32),
        cv2.HISTCMP_BHATTACHARYYA
    )

    return clamp(
        float(score),
        0.0,
        1.0
    )


# ============================================================
# TRACKED CAR
# ============================================================

class TrackedCar:

    def __init__(
        self,
        track_id,
        x,
        y,
        box,
        drivers,
        appearance=None
    ):

        self.id = track_id

        # ----------------------------------------------------
        # POSITION
        # ----------------------------------------------------

        self.x = float(x)
        self.y = float(y)

        self.vx = 0.0
        self.vy = 0.0

        self.box = box

        self.appearance = appearance

        # ----------------------------------------------------
        # TRACKING STATE
        # ----------------------------------------------------

        self.missed_frames = 0

        self.age = 1
        self.stable_frames = 1

        self.tracking_status = "NEW"

        self.confidence = 0.35

        self.uncertain_frames = 0

        self.was_occluded = False

        # Incremented whenever tracking is lost.
        # Prevents delayed OCR from being applied
        # after an uncertain reacquisition.

        self.tracking_epoch = 0

        # ----------------------------------------------------
        # NASCAR IDENTITY
        # ----------------------------------------------------

        self.car_number = None

        self.number_votes = Counter()

        self.driver_name = (
            drivers.get_driver_name(track_id)
        )

        self.identity_source = "PLACEHOLDER"

        self.identity_confirmed = False

        # ----------------------------------------------------
        # BEHAVIOR
        # ----------------------------------------------------

        self.current_behavior = "UNKNOWN"

        # ----------------------------------------------------
        # HISTORY
        # ----------------------------------------------------

        self.history = deque(maxlen=100)

        self.history.append((x, y))

    # ========================================================
    # MOTION PREDICTION
    # ========================================================

    def predict(self):

        steps = min(
            self.missed_frames + 1,
            8
        )

        decay = 0.85 ** self.missed_frames

        predicted_x = (
            self.x + self.vx * steps * decay
        )

        predicted_y = (
            self.y + self.vy * steps * decay
        )

        return predicted_x, predicted_y

    # ========================================================
    # UPDATE POSITION
    # ========================================================

    def update(
        self,
        x,
        y,
        box,
        appearance=None
    ):

        dx = x - self.x
        dy = y - self.y

        movement = math.hypot(dx, dy)

        if movement > MAX_TRACK_DISTANCE:
            return False

        was_missing = self.missed_frames > 0

        if was_missing:

            elapsed_frames = (
                self.missed_frames + 1
            )

            measured_vx = dx / elapsed_frames
            measured_vy = dy / elapsed_frames

        else:

            measured_vx = dx
            measured_vy = dy

        # ----------------------------------------------------
        # SMOOTH VELOCITY
        # ----------------------------------------------------

        self.vx = (
            0.65 * self.vx
            + 0.35 * measured_vx
        )

        self.vy = (
            0.65 * self.vy
            + 0.35 * measured_vy
        )

        # ----------------------------------------------------
        # POSITION
        # ----------------------------------------------------

        self.x = float(x)
        self.y = float(y)

        self.box = box

        self.age += 1

        self.missed_frames = 0

        # ----------------------------------------------------
        # APPEARANCE
        # ----------------------------------------------------

        if appearance is not None:

            if self.appearance is None:

                self.appearance = appearance.copy()

            elif not was_missing:

                self.appearance = (
                    (1.0 - APPEARANCE_UPDATE_RATE)
                    * self.appearance
                    + APPEARANCE_UPDATE_RATE
                    * appearance
                )

        # ----------------------------------------------------
        # RECOVERY
        # ----------------------------------------------------

        if was_missing:

            self.was_occluded = True

            self.tracking_status = "RECOVERING"

            self.confidence = min(
                self.confidence,
                RECOVERY_CONFIDENCE
            )

            self.stable_frames = 1

            self.uncertain_frames = (
                UNCERTAIN_RECOVERY_FRAMES
            )

            # Old OCR votes should not confirm a
            # potentially different physical car.

            self.number_votes.clear()

        else:

            self.stable_frames += 1

            if self.uncertain_frames > 0:

                self.uncertain_frames -= 1

                self.tracking_status = "RECOVERING"

            else:

                # Important V0.6.1 fix:
                # Confidence can increase again once
                # the recovery window has passed.

                self.confidence = clamp(
                    self.confidence
                    + MATCH_CONFIDENCE_GAIN,
                    0.0,
                    1.0
                )

                if (
                    self.stable_frames
                    >= TRACK_CONFIRM_FRAMES
                ):

                    self.tracking_status = "TRACKING"

                else:

                    self.tracking_status = "NEW"

        self.history.append(
            (self.x, self.y)
        )

        return True

    # ========================================================
    # MARK MISSING
    # ========================================================

    def mark_missing(self):

        if self.missed_frames == 0:

            self.tracking_epoch += 1

            self.number_votes.clear()

        self.missed_frames += 1

        self.stable_frames = 0

        self.confidence = clamp(
            self.confidence
            - MISSING_CONFIDENCE_LOSS,
            0.0,
            1.0
        )

        self.tracking_status = "OCCLUDED"

        self.was_occluded = True

        self.uncertain_frames = (
            UNCERTAIN_RECOVERY_FRAMES
        )

        self.current_behavior = "TRACKING_UNCERTAIN"

    # ========================================================
    # TRACK RELIABILITY
    # ========================================================

    def reliable(self):

        """
        Used for behavior recording.

        This is deliberately stricter than
        the requirements for attempting OCR.
        """

        return (
            self.missed_frames == 0
            and self.stable_frames >= MIN_STABLE_FRAMES
            and self.confidence >= MIN_RECORD_CONFIDENCE
            and self.uncertain_frames == 0
            and self.tracking_status == "TRACKING"
        )

    # ========================================================
    # OCR ELIGIBILITY
    # ========================================================

    def ocr_ready(self):

        """
        OCR can begin earlier than database recording.

        However, recently recovered tracks remain
        ineligible until tracking stabilizes.
        """

        return (
            self.missed_frames == 0
            and self.stable_frames >= OCR_MIN_STABLE_FRAMES
            and self.uncertain_frames == 0
            and self.tracking_status != "RECOVERING"
        )

    # ========================================================
    # ASSIGN NASCAR NUMBER
    # ========================================================

    def assign_number(
        self,
        number,
        drivers,
        manual=False
    ):

        number = normalize_number(number)

        if number is None:
            return False

        if not valid_car_number(number):
            return False

        # ----------------------------------------------------
        # MANUAL ASSIGNMENT
        # ----------------------------------------------------

        if manual:

            self.car_number = number

            self.driver_name = (
                get_driver_name(number)
            )

            self.identity_source = "MANUAL"

            self.identity_confirmed = True

            self.number_votes.clear()

            print(
                f"[MANUAL ID] "
                f"T{self.id} "
                f"#{number} "
                f"{self.driver_name}"
            )

            return True

        # ----------------------------------------------------
        # PROTECT CONFIRMED IDENTITIES
        # ----------------------------------------------------

        if self.identity_confirmed:
            return False

        # ----------------------------------------------------
        # EARLY OCR ELIGIBILITY
        # ----------------------------------------------------

        if not self.ocr_ready():
            return False

        # ----------------------------------------------------
        # VOTING
        # ----------------------------------------------------

        self.number_votes[number] += 1

        best_number, votes = (
            self.number_votes.most_common(1)[0]
        )

        if votes < OCR_CONFIRMATION_VOTES:
            return False

        second_votes = max(
            (
                count
                for key, count in self.number_votes.items()
                if key != best_number
            ),
            default=0
        )

        if votes - second_votes < OCR_VOTE_MARGIN:
            return False

        # ----------------------------------------------------
        # CONFIRM IDENTITY
        # ----------------------------------------------------

        self.car_number = best_number

        self.driver_name = (
            get_driver_name(best_number)
        )

        self.identity_source = "OCR_CONFIRMED"

        self.identity_confirmed = True

        print(
            f"[OCR CONFIRMED] "
            f"T{self.id} "
            f"#{best_number} "
            f"{self.driver_name}"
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

        self.last_removed = []

    # ========================================================
    # MATCH SCORE
    # ========================================================

    def match_score(
        self,
        track,
        detection
    ):

        x, y, box, appearance = detection

        # An old missing track is not allowed to
        # claim a newly detected object based
        # on its position alone.

        if (
            track.missed_frames
            > REACQUIRE_MAX_MISSED_FRAMES
        ):
            return None

        predicted = track.predict()

        position_distance = distance_between(
            predicted,
            (x, y)
        )

        actual_distance = distance_between(
            (track.x, track.y),
            (x, y)
        )

        max_distance = MAX_TRACK_DISTANCE

        if track.missed_frames > 0:

            max_distance = min(
                max_distance,
                REACQUIRE_MAX_DISTANCE
            )

        if actual_distance > max_distance:
            return None

        if position_distance > max_distance:
            return None

        old_area = box_area(track.box)
        new_area = box_area(box)

        size_ratio = max(
            old_area,
            new_area
        ) / max(
            1,
            min(old_area, new_area)
        )

        size_limit = 2.4

        if track.missed_frames > 0:

            size_limit = REACQUIRE_MAX_SIZE_RATIO

        if size_ratio > size_limit:
            return None

        color_distance = appearance_distance(
            track.appearance,
            appearance
        )

        if track.missed_frames > 0:

            # Do not reconnect an identified car
            # without usable appearance evidence.

            if (
                track.car_number is not None
                and (
                    track.appearance is None
                    or appearance is None
                )
            ):
                return None

        appearance_limit = MAX_APPEARANCE_DISTANCE

        if track.missed_frames > 0:

            appearance_limit *= (
                REACQUIRE_APPEARANCE_FACTOR
            )

        if (
            track.appearance is not None
            and appearance is not None
            and color_distance > appearance_limit
        ):

            return None

        score = (
            DISTANCE_WEIGHT * position_distance
            + APPEARANCE_WEIGHT * color_distance
            + SIZE_WEIGHT * abs(
                math.log(size_ratio)
            )
            + 0.15 * actual_distance
        )

        return score

    # ========================================================
    # UPDATE TRACKS
    # ========================================================

    def update(self, detections, frame):

        prepared = []

        for detection in detections:

            x, y, box = detection

            appearance = extract_appearance(
                frame,
                box
            )

            prepared.append(
                (x, y, box, appearance)
            )

        candidates = []

        track_options = {}
        detection_options = {}

        for track_id, track in self.tracks.items():

            for index, detection in enumerate(
                prepared
            ):

                score = self.match_score(
                    track,
                    detection
                )

                if score is None:
                    continue

                candidates.append(
                    (score, track_id, index)
                )

                track_options.setdefault(
                    track_id,
                    []
                ).append(score)

                detection_options.setdefault(
                    index,
                    []
                ).append(score)

        candidates.sort()

        matched_tracks = set()
        matched_detections = set()

        ambiguous_tracks = set()
        ambiguous_detections = set()

        # ----------------------------------------------------
        # DETECT AMBIGUOUS ASSOCIATIONS
        # ----------------------------------------------------

        for track_id, scores in track_options.items():

            if len(scores) < 2:
                continue

            scores.sort()

            if (
                scores[1] - scores[0]
                < MATCH_AMBIGUITY_MARGIN
            ):

                ambiguous_tracks.add(track_id)

        for index, scores in detection_options.items():

            if len(scores) < 2:
                continue

            scores.sort()

            if (
                scores[1] - scores[0]
                < MATCH_AMBIGUITY_MARGIN
            ):

                ambiguous_detections.add(index)

        # ----------------------------------------------------
        # MATCH UNAMBIGUOUS OBJECTS
        # ----------------------------------------------------

        for score, track_id, index in candidates:

            if track_id in matched_tracks:
                continue

            if index in matched_detections:
                continue

            if track_id in ambiguous_tracks:
                continue

            if index in ambiguous_detections:
                continue

            x, y, box, appearance = prepared[index]

            track = self.tracks[track_id]

            updated = track.update(
                x,
                y,
                box,
                appearance
            )

            if updated:

                matched_tracks.add(track_id)
                matched_detections.add(index)

        # ----------------------------------------------------
        # MISSING TRACKS
        # ----------------------------------------------------

        removed = []

        for track_id in list(self.tracks):

            if track_id in matched_tracks:
                continue

            track = self.tracks[track_id]

            track.mark_missing()

            # Keep identity temporarily, but do not
            # keep its rectangle visible indefinitely.

            hold_frames = (
                CLEANUP_IDENTIFIED_HOLD
                if track.car_number is not None
                else CLEANUP_UNKNOWN_HOLD
            )

            if track.missed_frames > hold_frames:

                removed.append(track_id)

                del self.tracks[track_id]

        self.last_removed = removed

        # ----------------------------------------------------
        # NEW TRACKS
        # ----------------------------------------------------

        for index, detection in enumerate(prepared):

            if index in matched_detections:
                continue

            if index in ambiguous_detections:
                continue

            x, y, box, appearance = detection

            near_missing = False

            for track in self.tracks.values():

                if track.missed_frames == 0:
                    continue

                # Long-missing tracks must not
                # suppress legitimate new vehicles.

                if (
                    track.missed_frames
                    > REACQUIRE_MAX_MISSED_FRAMES
                ):
                    continue

                if distance_between(
                    track.predict(),
                    (x, y)
                ) < 25:

                    near_missing = True
                    break

            if near_missing:
                continue

            track = TrackedCar(
                self.next_id,
                x,
                y,
                box,
                self.drivers,
                appearance
            )

            self.tracks[self.next_id] = track

            self.next_id += 1

        return self.tracks

    # ========================================================
    # DUPLICATE NUMBER PROTECTION
    # ========================================================

    def number_in_use(
        self,
        number,
        exclude_id=None
    ):

        number = normalize_number(number)

        for track in self.tracks.values():

            if track.id == exclude_id:
                continue

            # A stale last-known identity should
            # not prevent fresh OCR confirmation.

            if (
                track.missed_frames
                > REACQUIRE_MAX_MISSED_FRAMES
            ):
                continue

            if track.car_number == number:
                return True

        return False


# ============================================================
# COMPUTER VISION
# ============================================================

class VisionEngine:

    def __init__(self):

        self.background = (
            cv2.createBackgroundSubtractorMOG2(
                history=250,
                varThreshold=30,
                detectShadows=False
            )
        )

        self.kernel = np.ones(
            (3, 3),
            dtype=np.uint8
        )

    # ========================================================
    # DETECT MOVING OBJECTS
    # ========================================================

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

            x, y, w, h = cv2.boundingRect(
                contour
            )

            if (
                w > MAX_OBJECT_WIDTH
                or h > MAX_OBJECT_HEIGHT
            ):
                continue

            if w < 5 or h < 5:
                continue

            detections.append((
                x + w / 2,
                y + h / 2,
                (x, y, w, h)
            ))

        return detections



# ============================================================
# BACKGROUND NUMBER RECOGNITION - V0.6.2
# ============================================================

class NumberRecognizer:

    """
    Restores V0.3-style full-frame OCR.

    Unlike V0.6.1, this scans the complete racing
    image once rather than processing many vehicle
    crops with multiple Tesseract calls.

    OCR runs in a background worker.

    Recognized numbers are associated with vehicle
    positions captured at the same time as the image.

    Tracking epochs protect against assigning OCR
    results after a vehicle was lost and reacquired.
    """

    def __init__(self):

        self.executor = ThreadPoolExecutor(
            max_workers=1
        )

        self.future = None

        self.last_submit = 0.0

        self.scan_interval = 0.5

        self.total_scans = 0
        self.total_crops = 0

        self.raw_readings = 0
        self.valid_readings = 0

        self.accepted_votes = 0
        self.confirmed = 0

        self.rejected_stale = 0
        self.rejected_tracking = 0

        self.last_debug = time.monotonic()

    # ========================================================
    # FULL-FRAME OCR WORKER
    # ========================================================

    @staticmethod
    def scan_frame(frame, snapshots, captured_at):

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

        readings = []

        raw_count = 0
        valid_count = 0

        for i, raw_text in enumerate(data["text"]):

            text = re.sub(
                r"[^0-9]",
                "",
                raw_text
            )

            if not text:
                continue

            raw_count += 1

            if len(text) > 3:
                continue

            number = normalize_number(text)

            if not valid_car_number(number):
                continue

            try:
                confidence = float(
                    data["conf"][i]
                )
            except (ValueError, TypeError):
                continue

            if confidence < 30:
                continue

            valid_count += 1

            label_x = (
                data["left"][i]
                + data["width"][i] / 2
            ) / 2

            label_y = (
                data["top"][i]
                + data["height"][i] / 2
            ) / 2

            readings.append(
                (
                    number,
                    confidence,
                    label_x,
                    label_y
                )
            )

        # Match OCR text to vehicle positions
        # from the SAME video frame.

        candidates = []

        for number, confidence, label_x, label_y in readings:

            for snapshot in snapshots:

                track_id, x, y, epoch = snapshot

                dx = abs(x - label_x)
                dy = y - label_y

                # Restore the wider matching rules
                # used by the earlier working system.

                if dx > 65:
                    continue

                if not (-25 <= dy <= 90):
                    continue

                distance = math.hypot(
                    dx,
                    dy
                )

                if distance > 90:
                    continue

                candidates.append(
                    (
                        distance,
                        -confidence,
                        track_id,
                        epoch,
                        number
                    )
                )

        # Prefer spatially close matches.

        candidates.sort()

        used_tracks = set()
        used_numbers = set()

        results = []

        for (
            distance,
            negative_confidence,
            track_id,
            epoch,
            number
        ) in candidates:

            if track_id in used_tracks:
                continue

            if number in used_numbers:
                continue

            used_tracks.add(track_id)
            used_numbers.add(number)

            results.append(
                (
                    track_id,
                    epoch,
                    number,
                    -negative_confidence
                )
            )

        return (
            results,
            raw_count,
            valid_count,
            captured_at
        )

    # ========================================================
    # SUBMIT FRAME
    # ========================================================

    def submit(self, frame, tracks):

        now = time.monotonic()

        if now - self.last_submit < self.scan_interval:
            return

        if self.future is not None:
            return

        snapshots = []

        for track in tracks.values():

            if track.identity_confirmed:
                continue

            if not track.ocr_ready():
                continue

            snapshots.append(
                (
                    track.id,
                    track.x,
                    track.y,
                    track.tracking_epoch
                )
            )

        if not snapshots:
            return

        self.future = self.executor.submit(
            self.scan_frame,
            frame.copy(),
            snapshots,
            now
        )

        self.last_submit = now
        self.total_scans += 1

    # ========================================================
    # PROCESS RESULTS
    # ========================================================

    def process(self, tracks, drivers, tracker):

        if self.future is None:
            return

        if not self.future.done():
            return

        try:

            (
                results,
                raw_count,
                valid_count,
                captured_at
            ) = self.future.result()

        except Exception as exc:

            print(f"[OCR ERROR] {exc}")

            self.future = None
            return

        self.future = None

        self.raw_readings += raw_count
        self.valid_readings += valid_count

        # Allow more processing time than V0.6.1.
        # Matching uses capture-time positions,
        # not current positions.

        result_age = (
            time.monotonic() - captured_at
        )

        if result_age > 8.0:

            self.rejected_stale += len(results)

            return

        for (
            track_id,
            epoch,
            number,
            confidence
        ) in results:

            track = tracks.get(track_id)

            if track is None:

                self.rejected_tracking += 1
                continue

            if track.identity_confirmed:
                continue

            if track.tracking_epoch != epoch:

                self.rejected_tracking += 1
                continue

            if not track.ocr_ready():

                self.rejected_tracking += 1
                continue

            if tracker.number_in_use(
                number,
                exclude_id=track.id
            ):
                continue

            print(
                f"[OCR MATCH] "
                f"T{track.id} "
                f"#{number} "
                f"confidence={confidence:.0f}"
            )

            confirmed = track.assign_number(
                number,
                drivers,
                manual=False
            )

            self.accepted_votes += 1

            if confirmed:

                self.confirmed += 1

                print(
                    f"[NASCAR IDENTIFIED] "
                    f"T{track.id} "
                    f"#{track.car_number} "
                    f"{track.driver_name}"
                )

    # ========================================================
    # DEBUG STATISTICS
    # ========================================================

    def debug_stats(self, tracks):

        now = time.monotonic()

        if now - self.last_debug < 5.0:
            return

        self.last_debug = now

        active = sum(
            t.missed_frames == 0
            for t in tracks.values()
        )

        eligible = sum(
            not t.identity_confirmed and t.ocr_ready()
            for t in tracks.values()
        )

        identified = sum(
            t.identity_confirmed
            for t in tracks.values()
        )

        print(
            f"[VISION DEBUG] "
            f"Active={active} "
            f"OCR_Eligible={eligible} "
            f"OCR_Batches={self.total_scans} "
            f"Raw_Readings={self.raw_readings} "
            f"Valid_Readings={self.valid_readings} "
            f"Votes={self.accepted_votes} "
            f"Identified={identified} "
            f"Stale={self.rejected_stale} "
            f"TrackingRejected={self.rejected_tracking}"
        )

    # ========================================================
    # SAVE DEBUG IMAGES
    # ========================================================

    def save_debug_crops(self, frame, tracks):

        folder = Path("debug/ocr")

        folder.mkdir(
            parents=True,
            exist_ok=True
        )

        timestamp = int(time.time())

        # Save the full racing frame, which is
        # now what Tesseract actually receives.

        cv2.imwrite(
            str(folder / f"full_frame_{timestamp}.png"),
            frame
        )

        count = 0

        height, width = frame.shape[:2]

        for track in tracks.values():

            if track.missed_frames > 0:
                continue

            x, y, w, h = track.box

            padding = 18

            x1 = max(0, int(x - padding))
            y1 = max(0, int(y - padding))

            x2 = min(width, int(x + w + padding))
            y2 = min(height, int(y + h + padding))

            if x2 <= x1 or y2 <= y1:
                continue

            crop = frame[y1:y2, x1:x2]

            cv2.imwrite(
                str(
                    folder
                    / f"ocr_{timestamp}_T{track.id}.png"
                ),
                crop
            )

            count += 1

            if count >= 12:
                break

        print(
            f"[OCR DEBUG] Saved full frame "
            f"and {count} vehicle crops to {folder}"
        )

    # ========================================================
    # CLOSE
    # ========================================================

    def close(self):

        self.executor.shutdown(
            wait=True,
            cancel_futures=True
        )


# ============================================================
# APPLICATION
# ============================================================

class RaceVisionAI:

    def __init__(self):

        self.session_id = str(
            uuid.uuid4()
        )

        # ----------------------------------------------------
        # COMPONENTS
        # ----------------------------------------------------

        self.drivers = DriverManager()

        self.database = DecisionDatabase()

        self.behavior = BehaviorAnalyzer()

        self.geometry = TrackGeometry()

        self.pit_detector = PitLaneDetector()

        self.dashboard = RaceDashboard()

        self.vision = VisionEngine()

        self.tracker = ObjectTracker(
            self.drivers
        )

        self.recognizer = NumberRecognizer()

        # ----------------------------------------------------
        # TEAM SELECTION
        # ----------------------------------------------------

        self.team_cars = []

        self.selected_id = None

        # ----------------------------------------------------
        # SESSION
        # ----------------------------------------------------

        self.frame_count = 0

        self.last_commit = time.monotonic()

        self.last_observation = 0.0

        self.last_fps = 0.0

        # ----------------------------------------------------
        # DISPLAY
        # ----------------------------------------------------

        self.window_name = (
            "RaceVisionAI V0.6.2"
        )

        self.latest_frame = None

    # ========================================================
    # SESSION CONFIGURATION
    # ========================================================

    def configure(self):

        print()
        print("=" * 56)
        print("RACEVISION AI V0.7.1")
        print("OCR RECOVERY AND VEHICLE TRACKING")
        print("=" * 56)

        response = input(
            "\nEnter team car numbers (11,23,45): "
        )

        self.team_cars = []

        for raw in response.split(","):

            number = normalize_number(raw)

            if number is None:
                continue

            if not valid_car_number(number):
                continue

            if number in self.team_cars:
                continue

            self.team_cars.append(number)

            if len(self.team_cars) >= 3:
                break

        print()
        print("Team cars:", self.team_cars)
        print()
        print("Early OCR recognition enabled.")
        print("Appearance-assisted tracking enabled.")
        print("Background OCR enabled.")
        print("No simulator telemetry accessed.")
        print()

        print("Controls:")
        print("Click: Select vehicle")
        print("1/2/3: Assign team identity")
        print("L: Toggle lane overlay")
        print("D: Save OCR debug images")
        print("H: Show controls | M: Manual ID | Q: Quit")
        print()

    # ========================================================
    # TEAM VEHICLES
    # ========================================================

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

            distance = distance_between(
                (track.x, track.y),
                (x, y)
            )

            if distance < best_distance:

                closest = track

                best_distance = distance

        self.selected_id = (
            closest.id
            if closest
            else None
        )

    # ========================================================
    # MANUAL IDENTIFICATION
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
    # SUSPEND UNCERTAIN ANALYSIS
    # ========================================================

    def suspend_analysis(self, track):

        self.geometry.reset_track(
            track.id
        )

        track.current_behavior = (
            "TRACKING_UNCERTAIN"
        )

    # ========================================================
    # ANALYZE DRIVER BEHAVIOR
    # ========================================================

    def analyze(self, tracks):

        for track in tracks.values():

            if not track.reliable():

                self.suspend_analysis(
                    track
                )

                continue

            # ------------------------------------------------
            # PIT DETECTION
            # ------------------------------------------------

            pit_event = self.pit_detector.update(
                track
            )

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
                    f"[PIT] "
                    f"T{track.id} "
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

                self.geometry.reset_track(
                    track.id
                )

                continue

            if pit_event == "PIT_LANE_EXITED":

                track.current_behavior = pit_event

                self.geometry.reset_track(
                    track.id
                )

                continue

            # ------------------------------------------------
            # LANE ANALYSIS
            # ------------------------------------------------

            decision = self.geometry.analyze_track(
                track
            )

            if decision is None:

                track.current_behavior = (
                    "OFF_TRACK_OR_UNKNOWN"
                )

                continue

            if decision == "OBSERVING":
                continue

            track.current_behavior = decision

            # ------------------------------------------------
            # RECORD DECISION
            # ------------------------------------------------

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

        if (
            now - self.last_observation
            < 0.25
        ):
            return

        self.last_observation = now

        for track in tracks.values():

            if not track.reliable():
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
    # DISPLAY
    # ========================================================

    def draw(self, frame, tracks, fps):

        display = self.geometry.draw_overlay(
            frame
        )

        height, width = display.shape[:2]

        for track in tracks.values():

            if track.missed_frames > 0:
                if not SHOW_PREDICTED_TRACKS:
                    continue
                if getattr(track, "car_number", None) is None:
                    continue
                if track.missed_frames > GHOST_DISPLAY_FRAMES:
                    continue

            x, y, w, h = track.box

            # Green: reliable tracking

            color = (0, 255, 0)

            if track.missed_frames > 0:
                color = (0, 165, 255)

            # Orange: uncertain tracking

            if not track.reliable():

                color = (0, 140, 255)

            # Red: selected team

            if (
                self.is_team_car(track)
                and track.reliable()
            ):

                color = (0, 0, 255)

            # Yellow: selected vehicle

            if track.id == self.selected_id:

                color = (0, 255, 255)

            if track.missed_frames > 0:
                color = (0, 165, 255)

            cv2.rectangle(
                display,
                (x, y),
                (x + w, y + h),
                color,
                2
            )

            label = f"T{track.id}"

            if track.car_number:

                label += (
                    f" #{track.car_number}"
                )

            label += (
                f" {int(track.confidence * 100)}%"
            )

            cv2.putText(
                display,
                label,
                (
                    x,
                    max(15, y - 8)
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                color,
                1
            )

        selected = tracks.get(
            self.selected_id
        )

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


        # ================================================
        # CONTROLS UI
        # ================================================

        panel_h, panel_w = panel.shape[:2]

        cv2.putText(
            panel,
            "H: CONTROLS | M: MANUAL ID",
            (10, panel_h - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (180, 220, 220),
            1,
            cv2.LINE_AA
        )

        if getattr(self, "show_controls", False):

            controls = [
                "RACEVISIONAI CONTROLS",
                "",
                "H - Toggle this menu",
                "M - Manual NASCAR ID",
                "L - Toggle lane rings",
                "D - Save OCR debug crops",
                "1-3 - Assign team slot",
                "Q - Quit",
                "",
                "Click a tracking box to select"
            ]

            box_h = min(
                panel_h - 20,
                30 + len(controls) * 19
            )

            top = max(5, panel_h - box_h - 35)

            cv2.rectangle(
                panel,
                (5, top),
                (panel_w - 5, top + box_h),
                (15, 25, 38),
                -1
            )

            for i, line in enumerate(controls):

                yy = top + 23 + i * 19

                if yy >= panel_h - 10:
                    break

                cv2.putText(
                    panel,
                    line,
                    (13, yy),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.39,
                    (230, 235, 240),
                    1,
                    cv2.LINE_AA
                )

        if getattr(self, "manual_id_mode", False):

            message = (
                "MANUAL ID: #"
                + self.manual_id_digits
                + "_ ENTER=SAVE ESC=CANCEL"
            )

            cv2.rectangle(
                panel,
                (5, 5),
                (panel_w - 5, 40),
                (25, 42, 65),
                -1
            )

            cv2.putText(
                panel,
                message[:46],
                (10, 27),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                (0, 255, 255),
                1,
                cv2.LINE_AA
            )

        elif getattr(self, "controls_notice", ""):

            cv2.putText(
                panel,
                self.controls_notice[:43],
                (10, panel_h - 32),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                (0, 210, 255),
                1,
                cv2.LINE_AA
            )

        return np.hstack(
            (display, panel)
        )

    # ========================================================
    # MAIN APPLICATION
    # ========================================================

    def run(self):

        self.configure()

        self.show_controls = False
        self.manual_id_mode = False
        self.manual_id_digits = ""
        self.controls_notice = ""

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

            racing_image = screenshot[
                y:y+h,
                x:x+w
            ].copy()

            # ------------------------------------------------
            # TRACK CALIBRATION
            # ------------------------------------------------

            if not self.geometry.calibrate(
                racing_image
            ):

                return

            # ------------------------------------------------
            # PIT CALIBRATION
            # ------------------------------------------------

            if not self.pit_detector.calibrate(
                racing_image
            ):

                return

            # ------------------------------------------------
            # SCREEN REGION
            # ------------------------------------------------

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
            print("RaceVisionAI V0.7.1 running.")
            print("Press D to inspect OCR crops.")
            print("Press L for lane overlay.")
            print("Press Q to quit.")
            print()

            # =================================================
            # MAIN LOOP
            # =================================================

            while True:

                screenshot = np.array(
                    capture.grab(region)
                )

                frame = cv2.cvtColor(
                    screenshot,
                    cv2.COLOR_BGRA2BGR
                )

                self.latest_frame = frame

                # ------------------------------------------------
                # DETECTION
                # ------------------------------------------------

                detections = self.vision.detect(
                    frame
                )

                # ------------------------------------------------
                # TRACKING
                # ------------------------------------------------

                tracks = self.tracker.update(
                    detections,
                    frame
                )

                # ------------------------------------------------
                # CLEAN UP REMOVED TRACKS
                # ------------------------------------------------

                for removed_id in self.tracker.last_removed:

                    self.geometry.reset_track(
                        removed_id
                    )

                    if self.selected_id == removed_id:

                        self.selected_id = None

                # ------------------------------------------------
                # PROCESS COMPLETED OCR
                # ------------------------------------------------

                self.recognizer.process(
                    tracks,
                    self.drivers,
                    self.tracker
                )

                # ------------------------------------------------
                # SUBMIT NEW OCR
                # ------------------------------------------------

                self.recognizer.submit(
                    frame,
                    tracks
                )

                # ------------------------------------------------
                # OCR DEBUG OUTPUT
                # ------------------------------------------------

                self.recognizer.debug_stats(
                    tracks
                )

                # ------------------------------------------------
                # BEHAVIOR
                # ------------------------------------------------

                self.analyze(
                    tracks
                )

                # ------------------------------------------------
                # DATABASE
                # ------------------------------------------------

                self.record(
                    tracks
                )

                # ------------------------------------------------
                # FPS
                # ------------------------------------------------

                now = time.monotonic()

                fps = 1.0 / max(
                    now - last_frame,
                    0.0001
                )

                last_frame = now

                self.last_fps = fps

                # ------------------------------------------------
                # COMMIT
                # ------------------------------------------------

                if (
                    now - self.last_commit
                    >= 1
                ):

                    self.database.commit()

                    self.last_commit = now

                # ------------------------------------------------
                # DISPLAY
                # ------------------------------------------------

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

                # ============================================
                # MANUAL NUMBER ASSIGNMENT
                # ============================================

                if self.manual_id_mode:

                    if 48 <= key <= 57:

                        if len(self.manual_id_digits) < 3:
                            self.manual_id_digits += chr(key)

                        key = 255

                    elif key in (8, 127):

                        self.manual_id_digits = (
                            self.manual_id_digits[:-1]
                        )

                        key = 255

                    elif key in (10, 13):

                        selected = tracks.get(
                            self.selected_id
                        )

                        if selected is None:

                            self.controls_notice = (
                                "Select a car first"
                            )

                        elif not self.manual_id_digits:

                            self.controls_notice = (
                                "Enter a NASCAR number"
                            )

                        else:

                            number = int(
                                self.manual_id_digits
                            )

                            if self.tracker.number_in_use(
                                number,
                                exclude_id=selected.id
                            ):

                                self.controls_notice = (
                                    f"#{number} already assigned"
                                )

                            elif selected.assign_number(
                                number,
                                self.drivers,
                                manual=True
                            ):

                                self.controls_notice = (
                                    f"T{selected.id} assigned #{number}"
                                )

                                self.manual_id_mode = False
                                self.manual_id_digits = ""

                            else:

                                self.controls_notice = (
                                    "Invalid NASCAR number"
                                )

                        key = 255

                    elif key == 27:

                        self.manual_id_mode = False
                        self.manual_id_digits = ""

                        self.controls_notice = (
                            "Manual assignment cancelled"
                        )

                        key = 255

                    elif key != 255:

                        key = 255

                elif key == ord("h"):

                    self.show_controls = (
                        not self.show_controls
                    )

                    key = 255

                elif key == ord("m"):

                    selected = tracks.get(
                        self.selected_id
                    )

                    if selected is None:

                        self.controls_notice = (
                            "Click a tracked car first"
                        )

                    else:

                        self.manual_id_mode = True
                        self.manual_id_digits = ""

                        self.controls_notice = (
                            "Enter number, then press ENTER"
                        )

                    key = 255

                if key == ord("q"):
                    break

                if key == ord("l"):

                    self.geometry.toggle_overlay()

                if key == ord("d"):

                    self.recognizer.save_debug_crops(
                        frame,
                        tracks
                    )

                if key in (
                    ord("1"),
                    ord("2"),
                    ord("3")
                ):

                    self.assign_team_car(
                        key - ord("1")
                    )

                self.frame_count += 1

        print()
        print("RaceVisionAI stopped.")

    # ========================================================
    # CLOSE
    # ========================================================

    def close(self):

        self.recognizer.close()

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