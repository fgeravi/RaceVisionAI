"""
RaceVisionAI - Visual Behavior Analyzer

Analyzes:
- Screen-relative movement
- Movement direction changes
- Nearby-car interactions

This version uses observed geometry rather than ML.
"""

import math
import time
from collections import defaultdict


class BehaviorAnalyzer:

    def __init__(self):

        self.last_decision = {}

        self.last_event_time = defaultdict(float)

        self.previous_distances = {}

        self.decision_counts = defaultdict(
            lambda: defaultdict(int)
        )

    def analyze_movement(self, track):

        vx = track.vx
        vy = track.vy

        if abs(vx) < 1.5 and abs(vy) < 1.5:
            return "HOLDING_POSITION"

        if abs(vx) > abs(vy):

            if vx < 0:
                return "MOVING_LEFT"

            return "MOVING_RIGHT"

        if vy < 0:
            return "MOVING_UP"

        return "MOVING_DOWN"

    def should_record(self, track_id, decision):

        current_time = time.monotonic()

        previous = self.last_decision.get(track_id)

        elapsed = (
            current_time
            - self.last_event_time[track_id]
        )

        if previous != decision and elapsed >= 0.5:

            self.last_decision[track_id] = decision
            self.last_event_time[track_id] = current_time

            return True

        if elapsed >= 5.0:

            self.last_decision[track_id] = decision
            self.last_event_time[track_id] = current_time

            return True

        return False

    def record_count(self, track_id, decision):

        self.decision_counts[track_id][decision] += 1

    def find_interactions(self, tracks):

        interactions = []

        active = [
            track
            for track in tracks.values()
            if track.missed_frames == 0
        ]

        active_ids = {track.id for track in active}

        for key in list(self.previous_distances):

            if (
                key[0] not in active_ids
                or key[1] not in active_ids
            ):
                del self.previous_distances[key]

        for index, first in enumerate(active):

            for second in active[index + 1:]:

                distance = math.hypot(
                    first.x - second.x,
                    first.y - second.y
                )

                pair = tuple(sorted(
                    (first.id, second.id)
                ))

                previous_distance = (
                    self.previous_distances.get(pair)
                )

                self.previous_distances[pair] = distance

                if previous_distance is None:
                    continue

                if distance > 125:
                    continue

                change = distance - previous_distance

                if change < -2.5:

                    interactions.append((
                        first,
                        second,
                        "APPROACHING_CAR"
                    ))

                elif change > 2.5:

                    interactions.append((
                        first,
                        second,
                        "MOVING_AWAY"
                    ))

        return interactions
