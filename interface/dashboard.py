"""
RaceVisionAI V0.4
Dedicated Driver Intelligence Dashboard

Displays:
- Team car monitoring
- Selected driver identity
- Track position
- Current behavior
- Pit history
- Recent recorded decisions

Dashboard is OUTSIDE the camera image.
"""

import cv2
import numpy as np


class RaceDashboard:

    def __init__(self):

        self.width = 390

        self.background = (23, 23, 23)
        self.text = (235, 235, 235)
        self.muted = (165, 165, 165)
        self.red = (40, 40, 230)
        self.green = (80, 220, 80)
        self.yellow = (0, 220, 255)

    # ------------------------------------------
    # DRAW TEXT
    # ------------------------------------------

    def text_line(
        self,
        image,
        text,
        x,
        y,
        color=None,
        scale=0.48,
        thickness=1
    ):

        if color is None:
            color = self.text

        cv2.putText(
            image,
            str(text),
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            color,
            thickness,
            cv2.LINE_AA
        )

    def divider(self, panel, y):

        cv2.line(
            panel,
            (15, y),
            (self.width - 15, y),
            (65, 65, 65),
            1
        )

    # ------------------------------------------
    # BUILD DASHBOARD
    # ------------------------------------------

    def render(
        self,
        height,
        tracks,
        team_cars,
        selected,
        pit_detector,
        database,
        session_id,
        fps
    ):

        panel = np.full(
            (height, self.width, 3),
            self.background,
            dtype=np.uint8
        )

        y = 30

        self.text_line(
            panel,
            "RACEVISION AI",
            20,
            y,
            self.text,
            0.85,
            2
        )

        y += 27

        self.text_line(
            panel,
            "DRIVER INTELLIGENCE V0.4",
            20,
            y,
            self.muted,
            0.43
        )

        y += 25

        self.text_line(
            panel,
            f"FPS: {fps:.1f}",
            20,
            y,
            self.green
        )

        y += 20

        self.divider(panel, y)

        # --------------------------------------
        # TEAM MONITOR
        # --------------------------------------

        y += 28

        self.text_line(
            panel,
            "TEAM MONITOR",
            20,
            y,
            self.yellow,
            0.60,
            2
        )

        y += 27

        active = [
            t for t in tracks.values()
            if t.missed_frames == 0
        ]

        for number in team_cars:

            matches = [
                t for t in active
                if t.car_number == number
            ]

            if matches:

                status = "TRACKING"
                color = self.green

                if any(
                    pit_detector.get_status(t.id) == "PIT_LANE"
                    for t in matches
                ):
                    status = "IN PIT"
                    color = self.yellow

            else:

                status = "NOT VISIBLE"
                color = self.muted

            self.text_line(
                panel,
                f"#{number}",
                25,
                y,
                self.text
            )

            self.text_line(
                panel,
                status,
                135,
                y,
                color
            )

            y += 24

        y += 8

        self.divider(panel, y)

        # --------------------------------------
        # SELECTED DRIVER
        # --------------------------------------

        y += 28

        self.text_line(
            panel,
            "SELECTED DRIVER",
            20,
            y,
            self.yellow,
            0.60,
            2
        )

        y += 30

        if selected is None:

            self.text_line(
                panel,
                "Click a car to inspect it.",
                20,
                y,
                self.muted
            )

            return panel

        name = getattr(
            selected,
            "driver_name",
            "Unknown"
        )

        number = selected.car_number or "?"

        lines = [
            f"Track ID: T{selected.id}",
            f"Car Number: #{number}",
            f"Driver: {name}",
            f"Identity: {getattr(selected, 'identity_source', 'UNKNOWN')}",
            f"Sector: {getattr(selected, 'track_sector', 'UNKNOWN')}",
            f"Lane: {getattr(selected, 'racing_lane', 'UNKNOWN')}",
            f"Lane Position: {getattr(selected, 'lane_position', 0):.2f}",
            f"Behavior: {selected.current_behavior}"
        ]

        for line in lines:

            if y > height - 25:
                return panel

            self.text_line(
                panel,
                line,
                20,
                y,
                self.text,
                0.44
            )

            y += 24

        y += 5

        self.divider(panel, y)

        # --------------------------------------
        # PIT INTELLIGENCE
        # --------------------------------------

        y += 28

        self.text_line(
            panel,
            "PIT INTELLIGENCE",
            20,
            y,
            self.yellow,
            0.60,
            2
        )

        y += 28

        pit_status = pit_detector.get_status(
            selected.id
        )

        pit_count = pit_detector.get_pit_count(
            selected.id
        )

        pit_duration = pit_detector.get_pit_duration(
            selected.id
        )

        pit_lines = [
            f"Status: {pit_status}",
            f"Completed Visits: {pit_count}",
            f"Current Pit Time: {pit_duration:.1f}s",
            "Fuel Estimate: NOT AVAILABLE",
            "Tire Estimate: NOT AVAILABLE"
        ]

        for line in pit_lines:

            if y > height - 25:
                return panel

            self.text_line(
                panel,
                line,
                20,
                y,
                self.text,
                0.44
            )

            y += 24

        y += 5

        self.divider(panel, y)

        # --------------------------------------
        # RECENT DECISIONS
        # --------------------------------------

        y += 28

        if y > height - 25:
            return panel

        self.text_line(
            panel,
            "RECENT DECISIONS",
            20,
            y,
            self.yellow,
            0.60,
            2
        )

        y += 27

        decisions = database.get_decisions(
            session_id,
            selected.id,
            limit=6
        )

        for decision, timestamp in decisions:

            if y > height - 25:
                break

            label = decision.replace("_", " ")

            self.text_line(
                panel,
                label[:35],
                20,
                y,
                self.text,
                0.42
            )

            y += 22

        return panel
