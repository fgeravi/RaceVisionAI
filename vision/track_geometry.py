"""
RaceVisionAI V0.5
16-Point Oval Track Calibration

Features:
- 16-click track calibration
- Four concentric track boundaries
- Automatic inside/middle/outside lane regions
- Elliptical oval geometry
- Track-relative position detection
- Lane-change confirmation
- Boundary uncertainty filtering
- Lane-change cooldown
- Track sector awareness
- Visual lane overlay
- Compatible with RaceVisionAI V0.4 main.py
- Independent of simulator telemetry

Calibration:

At each of four locations:
    TOP
    BOTTOM
    LEFT
    RIGHT

Click four boundaries:
    1. Inner track edge
    2. Inside/middle divider
    3. Middle/outside divider
    4. Outer track edge

Total: 16 clicks.

The system constructs four elliptical boundaries
and identifies the three racing regions between them.

Designed for fixed-camera oval racing footage.
"""

import math
import time

import cv2


# ============================================================
# CONFIGURATION
# ============================================================

VERSION = "0.5"

LANE_NAMES = (
    "INSIDE",
    "MIDDLE",
    "OUTSIDE"
)

BOUNDARY_NAMES = (
    "INNER TRACK EDGE",
    "INSIDE / MIDDLE DIVIDER",
    "MIDDLE / OUTSIDE DIVIDER",
    "OUTER TRACK EDGE"
)

SIDES = (
    "TOP",
    "BOTTOM",
    "LEFT",
    "RIGHT"
)

BOUNDARY_COLORS = (
    (80, 220, 80),
    (0, 255, 255),
    (0, 165, 255),
    (220, 220, 220)
)

LANE_CONFIRM_SECONDS = 0.40
LANE_CHANGE_COOLDOWN = 0.50

BOUNDARY_MARGIN = 3.0

MIN_RADIUS = 15.0


# ============================================================
# TRACK GEOMETRY
# ============================================================

class TrackGeometry:

    def __init__(self):

        self.calibrated = False

        self.points = []

        self.boundaries = []

        self.cx = 0.0
        self.cy = 0.0

        self.track_width = 0.0
        self.track_height = 0.0

        self.last_sample = {}
        self.last_event = {}
        self.lane_states = {}

        self.show_overlay = True

    # ========================================================
    # CALIBRATION
    # ========================================================

    def calibrate(self, screenshot):

        self.calibrated = False

        self.points = []
        self.boundaries = []

        self.last_sample.clear()
        self.last_event.clear()
        self.lane_states.clear()

        height, width = screenshot.shape[:2]

        self.track_width = width
        self.track_height = height

        print()
        print("=" * 60)
        print("RACEVISIONAI V0.5")
        print("16-POINT OVAL CALIBRATION")
        print("=" * 60)

        print()
        print("You will click 16 points.")
        print()
        print("At each side of the oval, click:")
        print("1. Inner track edge")
        print("2. Inside/middle divider")
        print("3. Middle/outside divider")
        print("4. Outer track edge")
        print()
        print("Order:")
        print("TOP -> BOTTOM -> LEFT -> RIGHT")
        print()
        print("Controls:")
        print("LEFT CLICK: Add point")
        print("BACKSPACE: Undo")
        print("R: Restart")
        print("ENTER: Finish after 16 points")
        print("ESC: Cancel")
        print()

        window = "RaceVisionAI - 16 Point Calibration"

        cv2.namedWindow(
            window,
            cv2.WINDOW_NORMAL
        )

        def mouse(event, x, y, flags, userdata):

            if event != cv2.EVENT_LBUTTONDOWN:
                return

            if len(self.points) >= 16:
                return

            index = len(self.points)

            side_index = index // 4
            boundary_index = index % 4

            self.points.append(
                (int(x), int(y))
            )

            print(
                f"{index + 1}/16 "
                f"{SIDES[side_index]} | "
                f"{BOUNDARY_NAMES[boundary_index]} "
                f"({x}, {y})"
            )

        cv2.setMouseCallback(
            window,
            mouse
        )

        while True:

            display = screenshot.copy()

            index = len(self.points)

            # ------------------------------------------------
            # CURRENT INSTRUCTION
            # ------------------------------------------------

            if index < 16:

                side = SIDES[index // 4]

                boundary = BOUNDARY_NAMES[
                    index % 4
                ]

                instruction = (
                    f"{index + 1}/16 "
                    f"{side}: {boundary}"
                )

            else:

                instruction = (
                    "16/16 COMPLETE - PRESS ENTER"
                )

            # ------------------------------------------------
            # HEADER
            # ------------------------------------------------

            header_height = 75

            cv2.rectangle(
                display,
                (0, 0),
                (width, header_height),
                (15, 20, 27),
                -1
            )

            cv2.putText(
                display,
                instruction,
                (12, 29),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 255),
                2
            )

            cv2.putText(
                display,
                "Click inner to outer | R Reset | Backspace Undo",
                (12, 55),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.43,
                (230, 230, 230),
                1
            )

            # ------------------------------------------------
            # DRAW SELECTED POINTS
            # ------------------------------------------------

            for i, point in enumerate(self.points):

                color = BOUNDARY_COLORS[
                    i % 4
                ]

                cv2.circle(
                    display,
                    point,
                    5,
                    color,
                    -1
                )

                cv2.putText(
                    display,
                    str(i + 1),
                    (
                        point[0] + 7,
                        point[1] - 7
                    ),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.42,
                    color,
                    1
                )

            # ------------------------------------------------
            # CONNECT POINTS ACROSS EACH SIDE
            # ------------------------------------------------

            for side_index in range(4):

                start = side_index * 4

                side_points = self.points[
                    start:start + 4
                ]

                for i in range(
                    len(side_points) - 1
                ):

                    cv2.line(
                        display,
                        side_points[i],
                        side_points[i + 1],
                        (150, 150, 150),
                        1
                    )

            cv2.imshow(
                window,
                display
            )

            key = cv2.waitKey(30) & 0xFF

            # ------------------------------------------------
            # RESET
            # ------------------------------------------------

            if key == ord("r"):

                self.points.clear()

                print("Calibration restarted.")

            # ------------------------------------------------
            # UNDO
            # ------------------------------------------------

            elif key in (8, 127):

                if self.points:

                    removed = self.points.pop()

                    print(
                        f"Removed {removed}"
                    )

            # ------------------------------------------------
            # CANCEL
            # ------------------------------------------------

            elif key == 27:

                cv2.destroyWindow(window)

                return False

            # ------------------------------------------------
            # COMPLETE
            # ------------------------------------------------

            elif key in (10, 13):

                if len(self.points) != 16:

                    print(
                        "All 16 points are required."
                    )

                    continue

                if self.calculate_geometry():

                    break

                print(
                    "Invalid calibration. "
                    "Press R to restart or "
                    "Backspace to correct points."
                )

        cv2.destroyWindow(window)

        self.calibrated = True

        print()
        print("=" * 60)
        print("TRACK CALIBRATION COMPLETE")
        print("=" * 60)

        print()
        print("Inside lane: READY")
        print("Middle lane: READY")
        print("Outside lane: READY")
        print()
        print("Lane-change detection enabled.")
        print("Boundary uncertainty filtering enabled.")
        print("No simulator telemetry accessed.")
        print()

        return True

    # ========================================================
    # CONSTRUCT TRACK GEOMETRY
    # ========================================================

    def calculate_geometry(self):

        """
        Build four elliptical boundaries from
        their top, bottom, left, and right points.

        Each ellipse has its own center and radii.
        """

        boundaries = []

        for boundary_index in range(4):

            top = self.points[
                boundary_index
            ]

            bottom = self.points[
                4 + boundary_index
            ]

            left = self.points[
                8 + boundary_index
            ]

            right = self.points[
                12 + boundary_index
            ]

            # -----------------------------------------------
            # ELLIPSE CENTER
            # -----------------------------------------------

            cx = (
                left[0] + right[0]
            ) / 2.0

            cy = (
                top[1] + bottom[1]
            ) / 2.0

            # -----------------------------------------------
            # ELLIPSE RADII
            # -----------------------------------------------

            rx = (
                right[0] - left[0]
            ) / 2.0

            ry = (
                bottom[1] - top[1]
            ) / 2.0

            if (
                rx < MIN_RADIUS
                or ry < MIN_RADIUS
            ):

                return False

            boundaries.append({
                "name": BOUNDARY_NAMES[
                    boundary_index
                ],
                "cx": cx,
                "cy": cy,
                "rx": rx,
                "ry": ry
            })

        # ----------------------------------------------------
        # VALIDATE NESTING
        # ----------------------------------------------------

        # Every boundary should be larger than
        # the previous boundary.
        #
        # Validate this around the full ellipse,
        # not just at the four calibration points.

        for angle_index in range(72):

            angle = (
                2.0 * math.pi * angle_index / 72
            )

            previous_radius = None

            for boundary in boundaries:

                radius = self._ray_distance(
                    boundary,
                    angle
                )

                if radius is None:
                    return False

                if previous_radius is not None:

                    if radius <= previous_radius + 1.0:

                        return False

                previous_radius = radius

        self.boundaries = boundaries

        # Use the middle of the four ellipse centers
        # as a reference for progress/sector reporting.

        self.cx = sum(
            b["cx"] for b in boundaries
        ) / 4.0

        self.cy = sum(
            b["cy"] for b in boundaries
        ) / 4.0

        return True

    # ========================================================
    # RAY / ELLIPSE INTERSECTION
    # ========================================================

    def _ray_distance(self, boundary, angle):

        """
        Distance from the reference center along
        a ray until it meets an ellipse.

        Used only to validate nested boundaries.
        """

        # During initial validation, use a common
        # center estimated from the outer ellipse.

        if not hasattr(self, "_validation_center"):

            outer_top = self.points[3]
            outer_bottom = self.points[7]
            outer_left = self.points[11]
            outer_right = self.points[15]

            origin_x = (
                outer_left[0] + outer_right[0]
            ) / 2.0

            origin_y = (
                outer_top[1] + outer_bottom[1]
            ) / 2.0

        else:

            origin_x, origin_y = (
                self._validation_center
            )

        dx = math.cos(angle)
        dy = math.sin(angle)

        rx = boundary["rx"]
        ry = boundary["ry"]

        ox = origin_x - boundary["cx"]
        oy = origin_y - boundary["cy"]

        a = (
            (dx * dx) / (rx * rx)
            + (dy * dy) / (ry * ry)
        )

        b = 2.0 * (
            (ox * dx) / (rx * rx)
            + (oy * dy) / (ry * ry)
        )

        c = (
            (ox * ox) / (rx * rx)
            + (oy * oy) / (ry * ry)
            - 1.0
        )

        discriminant = b * b - 4.0 * a * c

        if discriminant < 0:
            return None

        root = math.sqrt(discriminant)

        t1 = (-b - root) / (2.0 * a)
        t2 = (-b + root) / (2.0 * a)

        positive = [
            value
            for value in (t1, t2)
            if value >= 0
        ]

        if not positive:
            return None

        return max(positive)

    # ========================================================
    # ELLIPSE DISTANCE
    # ========================================================

    def ellipse_distance(self, boundary, x, y):

        """
        Approximate signed distance from an ellipse.

        Negative: inside
        Positive: outside

        Distance is expressed approximately in pixels.
        """

        dx = (
            x - boundary["cx"]
        )

        dy = (
            y - boundary["cy"]
        )

        rx = boundary["rx"]
        ry = boundary["ry"]

        normalized = math.sqrt(
            (dx / rx) ** 2
            + (dy / ry) ** 2
        )

        scale = min(rx, ry)

        return (
            normalized - 1.0
        ) * scale

    # ========================================================
    # IDENTIFY RACING LANE
    # ========================================================

    def identify_lane(self, x, y):

        if not self.calibrated:
            return None

        distances = [
            self.ellipse_distance(
                boundary,
                x,
                y
            )
            for boundary in self.boundaries
        ]

        # ----------------------------------------------------
        # BOUNDARY UNCERTAINTY
        # ----------------------------------------------------

        for distance in distances:

            if abs(distance) < BOUNDARY_MARGIN:

                return None

        # ----------------------------------------------------
        # INNER FIELD
        # ----------------------------------------------------

        if distances[0] < 0:

            return None

        # ----------------------------------------------------
        # INSIDE LANE
        # ----------------------------------------------------

        if (
            distances[0] > 0
            and distances[1] < 0
        ):

            return "INSIDE"

        # ----------------------------------------------------
        # MIDDLE LANE
        # ----------------------------------------------------

        if (
            distances[1] > 0
            and distances[2] < 0
        ):

            return "MIDDLE"

        # ----------------------------------------------------
        # OUTSIDE LANE
        # ----------------------------------------------------

        if (
            distances[2] > 0
            and distances[3] < 0
        ):

            return "OUTSIDE"

        return None

    # ========================================================
    # TRACK COORDINATES
    # ========================================================

    def get_coordinates(self, x, y):

        if not self.calibrated:
            return None

        lane = self.identify_lane(
            x,
            y
        )

        if lane is None:
            return None

        lane_index = (
            LANE_NAMES.index(lane)
        )

        lane_position = (
            lane_index + 0.5
        ) / 3.0

        dx = x - self.cx
        dy = y - self.cy

        # ----------------------------------------------------
        # TRACK SECTOR
        # ----------------------------------------------------

        outer = self.boundaries[3]

        normalized_x = dx / max(
            outer["rx"],
            1.0
        )

        normalized_y = dy / max(
            outer["ry"],
            1.0
        )

        if abs(normalized_x) > abs(normalized_y):

            if dx < 0:

                sector = "LEFT_TURN"

            else:

                sector = "RIGHT_TURN"

        else:

            if dy < 0:

                sector = "TOP_STRAIGHT"

            else:

                sector = "BOTTOM_STRAIGHT"

        # ----------------------------------------------------
        # APPROXIMATE LAP PROGRESS
        # ----------------------------------------------------

        angle = math.atan2(
            -normalized_y,
            normalized_x
        )

        progress = (
            angle % math.tau
        ) / math.tau

        return {
            "progress": progress,
            "lane_position": lane_position,
            "lane": lane,
            "sector": sector
        }

    # ========================================================
    # ANALYZE TRACKED VEHICLE
    # ========================================================

    def analyze_track(self, track):

        coordinates = self.get_coordinates(
            track.x,
            track.y
        )

        if coordinates is None:

            return None

        now = time.monotonic()

        detected_lane = coordinates["lane"]

        track.track_progress = (
            coordinates["progress"]
        )

        track.track_sector = (
            coordinates["sector"]
        )

        track.lane_position = (
            coordinates["lane_position"]
        )

        # ----------------------------------------------------
        # INITIALIZE TRACK
        # ----------------------------------------------------

        if track.id not in self.lane_states:

            self.lane_states[track.id] = {

                "confirmed_lane": None,

                "candidate_lane": detected_lane,

                "candidate_since": now,

                "last_change": 0.0
            }

            track.racing_lane = "UNKNOWN"

            return "OBSERVING"

        state = self.lane_states[
            track.id
        ]

        # ----------------------------------------------------
        # INITIAL LANE CONFIRMATION
        # ----------------------------------------------------

        if state["confirmed_lane"] is None:

            if detected_lane != state["candidate_lane"]:

                state["candidate_lane"] = detected_lane
                state["candidate_since"] = now

                return "OBSERVING"

            if (
                now - state["candidate_since"]
                < LANE_CONFIRM_SECONDS
            ):

                return "OBSERVING"

            state["confirmed_lane"] = detected_lane

            track.racing_lane = detected_lane

            return "HOLDING_LANE"

        # ----------------------------------------------------
        # CONFIRMED LANE
        # ----------------------------------------------------

        confirmed_lane = state["confirmed_lane"]

        track.racing_lane = confirmed_lane

        # ----------------------------------------------------
        # HOLDING CURRENT LANE
        # ----------------------------------------------------

        if detected_lane == confirmed_lane:

            state["candidate_lane"] = confirmed_lane
            state["candidate_since"] = now

            return "HOLDING_LANE"

        # ----------------------------------------------------
        # NEW LANE CANDIDATE
        # ----------------------------------------------------

        if detected_lane != state["candidate_lane"]:

            state["candidate_lane"] = detected_lane
            state["candidate_since"] = now

            return "OBSERVING"

        # ----------------------------------------------------
        # STABILITY CHECK
        # ----------------------------------------------------

        if (
            now - state["candidate_since"]
            < LANE_CONFIRM_SECONDS
        ):

            return "OBSERVING"

        # ----------------------------------------------------
        # COOLDOWN
        # ----------------------------------------------------

        if (
            now - state["last_change"]
            < LANE_CHANGE_COOLDOWN
        ):

            return "OBSERVING"

        # ----------------------------------------------------
        # CONFIRM LANE CHANGE
        # ----------------------------------------------------

        previous_lane = confirmed_lane

        new_lane = detected_lane

        state["confirmed_lane"] = new_lane
        state["candidate_lane"] = new_lane

        state["candidate_since"] = now
        state["last_change"] = now

        track.racing_lane = new_lane

        decision = (
            f"{previous_lane}_TO_{new_lane}"
        )

        self.last_event[track.id] = {
            "time": now,
            "decision": decision,
            "previous_lane": previous_lane,
            "new_lane": new_lane
        }

        self.last_sample[track.id] = (
            now,
            track.lane_position,
            new_lane
        )

        print(
            f"[LANE CHANGE] "
            f"T{track.id} "
            f"#{track.car_number or '?'} "
            f"{decision}"
        )

        return decision

    # ========================================================
    # DRAW CALIBRATED LANES
    # ========================================================

    def draw_overlay(self, frame):

        display = frame.copy()

        if not self.calibrated:
            return display

        if not self.show_overlay:
            return display

        for index, boundary in enumerate(
            self.boundaries
        ):

            color = BOUNDARY_COLORS[index]

            center = (
                round(boundary["cx"]),
                round(boundary["cy"])
            )

            axes = (
                round(boundary["rx"]),
                round(boundary["ry"])
            )

            cv2.ellipse(
                display,
                center,
                axes,
                0,
                0,
                360,
                color,
                2
            )

        # ----------------------------------------------------
        # LANE LEGEND
        # ----------------------------------------------------

        legend = (
            ("INSIDE", (80, 220, 80)),
            ("MIDDLE", (0, 255, 255)),
            ("OUTSIDE", (0, 165, 255))
        )

        x = 15
        y = display.shape[0] - 85

        cv2.rectangle(
            display,
            (5, y - 20),
            (155, y + 75),
            (15, 20, 27),
            -1
        )

        for label, color in legend:

            cv2.putText(
                display,
                label,
                (x, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                color,
                1
            )

            y += 25

        return display

    # ========================================================
    # TOGGLE OVERLAY
    # ========================================================

    def toggle_overlay(self):

        self.show_overlay = (
            not self.show_overlay
        )

        print(
            "Lane overlay:",
            "ON" if self.show_overlay else "OFF"
        )

    # ========================================================
    # RESET TRACK HISTORY
    # ========================================================

    def reset_track(self, track_id):

        self.last_sample.pop(
            track_id,
            None
        )

        self.last_event.pop(
            track_id,
            None
        )

        self.lane_states.pop(
            track_id,
            None
        )