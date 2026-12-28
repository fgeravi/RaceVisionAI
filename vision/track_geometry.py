"""
RaceVisionAI V0.3
Track Geometry and Directional Awareness

Converts screen coordinates into:
- Track progress
- Inside/middle/outside lane
- Track sector
- Track-relative lateral movement

Designed for a fixed-camera, counterclockwise,
stadium-shaped oval racetrack.

No simulator telemetry is used.
"""

import math
import time

import cv2


class TrackGeometry:

    POINT_LABELS = [
        "OUTER TOP",
        "OUTER RIGHT",
        "OUTER BOTTOM",
        "OUTER LEFT",
        "INNER TOP",
        "INNER RIGHT",
        "INNER BOTTOM",
        "INNER LEFT",
    ]

    def __init__(self):

        self.points = []
        self.calibrated = False

        self.cx = 0.0
        self.cy = 0.0

        self.inner_radius = 0.0
        self.outer_radius = 0.0

        self.left_center = 0.0
        self.right_center = 0.0

        self.straight_length = 0.0
        self.lap_length = 0.0

        self.last_sample = {}
        self.last_event = {}

    # ------------------------------------------------
    # TRACK CALIBRATION
    # ------------------------------------------------

    def calibrate(self, screenshot):

        """
        User clicks eight track-boundary points.

        Outer:
        Top, right, bottom, left.

        Inner:
        Top, right, bottom, left.
        """

        self.points = []

        window = "RaceVisionAI - Track Calibration"

        cv2.namedWindow(
            window,
            cv2.WINDOW_NORMAL
        )

        def mouse(event, x, y, flags, userdata):

            if event != cv2.EVENT_LBUTTONDOWN:
                return

            if len(self.points) >= 8:
                return

            self.points.append((x, y))

            print(
                f"{len(self.points)}/8 "
                f"{self.POINT_LABELS[len(self.points)-1]}: "
                f"({x}, {y})"
            )

        cv2.setMouseCallback(window, mouse)

        print()
        print("=" * 50)
        print("RACEVISIONAI TRACK CALIBRATION")
        print("=" * 50)
        print()
        print("Click the following points:")
        print()
        
        for index, label in enumerate(self.POINT_LABELS):

            print(f"{index + 1}. {label}")

        print()
        print("Click outer boundaries first.")
        print("Then click inner boundaries.")
        print("Press R to restart calibration.")
        print("Press ESC to cancel.")
        print()

        while True:

            display = screenshot.copy()

            index = len(self.points)

            if index < 8:

                instruction = (
                    f"CLICK {index + 1}/8: "
                    f"{self.POINT_LABELS[index]}"
                )

            else:

                instruction = (
                    "CALIBRATION COMPLETE - PRESS ENTER"
                )

            cv2.rectangle(
                display,
                (5, 5),
                (min(display.shape[1]-1, 600), 50),
                (20, 20, 20),
                -1
            )

            cv2.putText(
                display,
                instruction,
                (15, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2
            )

            for i, point in enumerate(self.points):

                color = (
                    (0, 0, 255)
                    if i < 4
                    else (0, 255, 0)
                )

                cv2.circle(
                    display,
                    point,
                    6,
                    color,
                    -1
                )

                cv2.putText(
                    display,
                    str(i + 1),
                    (point[0] + 8, point[1] - 8),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    2
                )

            cv2.imshow(window, display)

            key = cv2.waitKey(30) & 0xFF

            if key == ord("r"):

                self.points = []
                print("Calibration restarted.")

            elif key == 27:

                cv2.destroyWindow(window)
                return False

            elif key in (10, 13) and len(self.points) == 8:

                break

        cv2.destroyWindow(window)

        self.calculate_geometry()

        return self.calibrated

    # ------------------------------------------------
    # BUILD OVAL MODEL
    # ------------------------------------------------

    def calculate_geometry(self):

        outer = self.points[:4]
        inner = self.points[4:]

        outer_left = outer[3][0]
        outer_right = outer[1][0]

        outer_top = outer[0][1]
        outer_bottom = outer[2][1]

        inner_left = inner[3][0]
        inner_right = inner[1][0]

        inner_top = inner[0][1]
        inner_bottom = inner[2][1]

        outer_cx = (outer_left + outer_right) / 2
        outer_cy = (outer_top + outer_bottom) / 2

        inner_cx = (inner_left + inner_right) / 2
        inner_cy = (inner_top + inner_bottom) / 2

        self.cx = (outer_cx + inner_cx) / 2
        self.cy = (outer_cy + inner_cy) / 2

        outer_rx = (outer_right - outer_left) / 2
        outer_ry = (outer_bottom - outer_top) / 2

        inner_rx = (inner_right - inner_left) / 2
        inner_ry = (inner_bottom - inner_top) / 2

        self.outer_radius = outer_ry
        self.inner_radius = inner_ry

        # Stadium oval:
        # two straight sections joined by semicircles.
        #
        # The bends share approximately the same centers.

        outer_half_straight = outer_rx - outer_ry
        inner_half_straight = inner_rx - inner_ry

        half_straight = (
            outer_half_straight
            + inner_half_straight
        ) / 2

        if (
            self.inner_radius <= 0
            or self.outer_radius <= self.inner_radius
            or half_straight < 0
        ):

            raise ValueError(
                "Invalid track calibration. "
                "Select the outer and inner boundaries carefully."
            )

        self.left_center = self.cx - half_straight
        self.right_center = self.cx + half_straight

        self.straight_length = (
            self.right_center - self.left_center
        )

        middle_radius = (
            self.inner_radius + self.outer_radius
        ) / 2

        self.lap_length = (
            2 * self.straight_length
            + 2 * math.pi * middle_radius
        )

        self.calibrated = True

        print()
        print("Track geometry calibrated.")
        print(f"Center: ({self.cx:.1f}, {self.cy:.1f})")
        print(f"Inner radius: {self.inner_radius:.1f}")
        print(f"Outer radius: {self.outer_radius:.1f}")
        print()

    # ------------------------------------------------
    # TRACK COORDINATES
    # ------------------------------------------------

    def get_coordinates(self, x, y):

        if not self.calibrated:
            return None

        # Find nearest point on the straight portion
        # between the two semicircular turn centers.

        nearest_x = max(
            self.left_center,
            min(self.right_center, x)
        )

        dx = x - nearest_x
        dy = y - self.cy

        radial_distance = math.hypot(dx, dy)

        track_width = (
            self.outer_radius - self.inner_radius
        )

        lane_position = (
            radial_distance - self.inner_radius
        ) / track_width

        if not -0.15 <= lane_position <= 1.15:
            return None

        lane_position = max(
            0.0,
            min(1.0, lane_position)
        )

        middle_radius = (
            self.inner_radius + self.outer_radius
        ) / 2

        # Clockwise screen geometry is converted to
        # counterclockwise racing progress.
        #
        # Starting reference: top of right-hand turn.
        #
        # Top straight -> left turn ->
        # bottom straight -> right turn.

        if x < self.left_center:

            sector = "LEFT_TURN"

            angle = math.atan2(
                -(y - self.cy),
                x - self.left_center
            )

            if angle < math.pi / 2:
                angle += 2 * math.pi

            progress_distance = (
                self.straight_length
                + (angle - math.pi / 2)
                * middle_radius
            )

        elif x > self.right_center:

            sector = "RIGHT_TURN"

            angle = math.atan2(
                -(y - self.cy),
                x - self.right_center
            )

            if angle < 3 * math.pi / 2:
                angle += 2 * math.pi

            progress_distance = (
                2 * self.straight_length
                + math.pi * middle_radius
                + (angle - 3 * math.pi / 2)
                * middle_radius
            )

        elif y <= self.cy:

            sector = "TOP_STRAIGHT"

            progress_distance = (
                self.right_center - x
            )

        else:

            sector = "BOTTOM_STRAIGHT"

            progress_distance = (
                self.straight_length
                + math.pi * middle_radius
                + (x - self.left_center)
            )

        progress = (
            progress_distance / self.lap_length
        ) % 1.0

        if lane_position < 1 / 3:

            lane = "INSIDE"

        elif lane_position < 2 / 3:

            lane = "MIDDLE"

        else:

            lane = "OUTSIDE"

        return {
            "progress": progress,
            "lane_position": lane_position,
            "lane": lane,
            "sector": sector,
        }

    # ------------------------------------------------
    # TRACK-RELATIVE MOVEMENT
    # ------------------------------------------------

    def analyze_track(self, track):

        """
        Compare current and earlier lane positions.

        Distinguishes lateral movement from normal
        progress around the oval.

        Movement events are time-windowed to reduce
        frame-to-frame noise.
        """

        coordinates = self.get_coordinates(
            track.x,
            track.y
        )

        if coordinates is None:
            return None

        now = time.monotonic()

        track.track_progress = coordinates["progress"]
        track.lane_position = coordinates["lane_position"]
        track.racing_lane = coordinates["lane"]
        track.track_sector = coordinates["sector"]

        previous = self.last_sample.get(track.id)

        if previous is None:

            self.last_sample[track.id] = (
                now,
                track.lane_position,
                track.racing_lane
            )

            return "OBSERVING"

        previous_time, previous_position, previous_lane = previous

        elapsed = now - previous_time

        # Compare changes over at least 0.4 seconds,
        # rather than classifying individual frames.

        if elapsed < 0.4:
            return "OBSERVING"

        lateral_change = (
            track.lane_position - previous_position
        )

        if lateral_change > 0.12:

            decision = "MOVING_OUTSIDE"

        elif lateral_change < -0.12:

            decision = "MOVING_INSIDE"

        else:

            decision = "HOLDING_LANE"

        # Record explicit lane transitions.
        if previous_lane != track.racing_lane:

            decision = (
                f"{previous_lane}_TO_{track.racing_lane}"
            )

        self.last_sample[track.id] = (
            now,
            track.lane_position,
            track.racing_lane
        )

        return decision
