"""
RaceVisionAI V0.4
Visual Pit Lane Intelligence

Detects:
- Pit lane entry
- Pit lane exit
- Possible pit service

Uses camera coordinates only.
Does not access simulator telemetry.
"""

import time
import cv2
import numpy as np


class PitLaneDetector:

    def __init__(self):

        self.points = []
        self.polygon = None

        self.calibrated = False

        self.states = {}
        self.pit_counts = {}

        self.confirm_seconds = 0.30
        self.service_seconds = 1.5

    # ------------------------------------------
    # CALIBRATION
    # ------------------------------------------

    def calibrate(self, frame):

        self.points = []
        self.calibrated = False

        window = "RaceVisionAI - Pit Calibration"

        cv2.namedWindow(
            window,
            cv2.WINDOW_NORMAL
        )

        def mouse(event, x, y, flags, userdata):

            if event == cv2.EVENT_LBUTTONDOWN:

                self.points.append((x, y))

                print(
                    f"Pit boundary point {len(self.points)}: "
                    f"{x}, {y}"
                )

        cv2.setMouseCallback(window, mouse)

        print()
        print("PIT LANE CALIBRATION")
        print("--------------------")
        print("Click around the pit-road boundary.")
        print("Use at least 3 points.")
        print("ENTER: Finish")
        print("R: Reset")
        print("ESC: Cancel")
        print()

        while True:

            display = frame.copy()

            for point in self.points:

                cv2.circle(
                    display,
                    point,
                    5,
                    (0, 255, 255),
                    -1
                )

            for i in range(1, len(self.points)):

                cv2.line(
                    display,
                    self.points[i - 1],
                    self.points[i],
                    (0, 255, 255),
                    2
                )

            if len(self.points) >= 3:

                cv2.line(
                    display,
                    self.points[-1],
                    self.points[0],
                    (0, 255, 255),
                    1
                )

            cv2.putText(
                display,
                "SELECT PIT ROAD - ENTER TO FINISH",
                (15, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2
            )

            cv2.imshow(window, display)

            key = cv2.waitKey(30) & 0xFF

            if key == ord("r"):

                self.points = []

            elif key == 27:

                cv2.destroyWindow(window)
                return False

            elif key in (10, 13):

                if len(self.points) >= 3:
                    break

                print("Select at least 3 points.")

        cv2.destroyWindow(window)

        self.polygon = np.array(
            self.points,
            dtype=np.int32
        )

        self.calibrated = True

        print("Pit lane calibrated successfully.")

        return True

    # ------------------------------------------
    # CHECK LOCATION
    # ------------------------------------------

    def is_in_pit(self, x, y):

        if not self.calibrated:
            return False

        result = cv2.pointPolygonTest(
            self.polygon,
            (float(x), float(y)),
            False
        )

        return result >= 0

    # ------------------------------------------
    # OBSERVE CAR
    # ------------------------------------------

    def update(self, track):

        track_id = track.id

        now = time.monotonic()

        inside = self.is_in_pit(
            track.x,
            track.y
        )

        if track_id not in self.states:

            self.states[track_id] = {
                "inside": inside,
                "candidate": inside,
                "candidate_since": now,
                "entry_time": now if inside else None,
                "last_motion_time": now,
                "service_recorded": False,
                "seen_outside": not inside,
                "active_visit": False
            }

            return None

        state = self.states[track_id]

        # Track boundary changes separately from
        # confirmed pit-lane transitions.

        if inside != state["candidate"]:

            state["candidate"] = inside
            state["candidate_since"] = now

        stable_duration = (
            now - state["candidate_since"]
        )

        # Only confirm a transition after the
        # object remains on that side of the
        # boundary for the required duration.

        if (
            stable_duration >= self.confirm_seconds
            and inside != state["inside"]
        ):

            previous = state["inside"]

            state["inside"] = inside

            if inside and not previous:

                state["entry_time"] = now
                state["last_motion_time"] = now
                state["service_recorded"] = False

                if state["seen_outside"]:

                    state["active_visit"] = True

                    return "PIT_LANE_ENTERED"

            elif previous and not inside:

                state["entry_time"] = None
                state["service_recorded"] = False
                state["seen_outside"] = True

                if state["active_visit"]:

                    state["active_visit"] = False

                    self.pit_counts[track_id] = (
                        self.pit_counts.get(track_id, 0)
                        + 1
                    )

                    return "PIT_LANE_EXITED"

        # A car initially observed in the pit
        # does not automatically count as an entry.

        if not state["inside"]:

            state["seen_outside"] = True

            return None

        # Detect a possible stationary period.
        #
        # This is only a candidate service event.
        # Motion-based tracking may be unreliable
        # when cars stop.

        if state["inside"] and state["active_visit"]:

            speed = np.hypot(
                track.vx,
                track.vy
            )

            if speed > 1.5:

                state["last_motion_time"] = now

            stopped_duration = (
                now - state["last_motion_time"]
            )

            if (
                stopped_duration >= self.service_seconds
                and not state["service_recorded"]
            ):

                state["service_recorded"] = True

                return "POSSIBLE_PIT_SERVICE"

        return None

    # ------------------------------------------
    # INFORMATION
    # ------------------------------------------

    def get_status(self, track_id):

        state = self.states.get(track_id)

        if state is None:
            return "UNKNOWN"

        if state["inside"]:
            return "PIT_LANE"

        return "ON_TRACK"

    def get_pit_count(self, track_id):

        return self.pit_counts.get(
            track_id,
            0
        )

    def get_pit_duration(self, track_id):

        state = self.states.get(track_id)

        if not state:
            return 0.0

        if not state["inside"]:
            return 0.0

        if state["entry_time"] is None:
            return 0.0

        return max(
            0.0,
            time.monotonic() - state["entry_time"]
        )
