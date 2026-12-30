"""
RaceVisionAI - Driver Identity Management

Provides placeholder driver identities and optional
real driver names from a user-supplied roster.

A recognized car number is not automatically treated
as proof of a real driver's identity.
"""

import json
from pathlib import Path


MOCK_NAMES = [
    "Alex Mercer",
    "Ryan Carter",
    "Jordan Hayes",
    "Tyler Brooks",
    "Ethan Walker",
    "Logan Mitchell",
    "Dylan Parker",
    "Connor Blake",
    "Austin Reed",
    "Mason Bennett",
    "Noah Collins",
    "Chase Morgan",
    "Liam Foster",
    "Cole Harrison",
    "Jackson Turner",
    "Cameron Ellis",
    "Nathan Brooks",
    "Caleb Richardson",
    "Owen Sullivan",
    "Lucas Anderson"
]


class DriverManager:

    def __init__(self):

        self.roster = {}
        self.load_roster()

    def load_roster(self):

        path = Path("database/roster.json")

        if not path.exists():
            return

        with open(path, "r") as file:
            self.roster = json.load(file)

    def get_driver_name(self, track_id, car_number=None):

        if car_number:

            number = str(car_number)

            if number in self.roster:
                return self.roster[number]

        index = (track_id - 1) % len(MOCK_NAMES)

        return MOCK_NAMES[index]

    def get_identity_source(self, car_number):

        if (
            car_number
            and str(car_number) in self.roster
        ):
            return "ROSTER"

        return "PLACEHOLDER"
