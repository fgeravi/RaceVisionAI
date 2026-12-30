"""
RaceVisionAI
2026 NASCAR Cup Series Driver Database

Includes:
- 36 regular Cup Series entries
- Selected part-time entries
- Driver names
- Teams
- Manufacturers
- Valid NASCAR car numbers

IMPORTANT:
Car numbers can have multiple drivers during
a season. Race-specific assignments should
eventually override this default database.

This module contains static roster information.
It does not access simulator telemetry.
"""

# ============================================================
# FULL 2026 NASCAR CUP SERIES ROSTER
# ============================================================

NASCAR_ROSTER = {

    1: {
        "name": "Ross Chastain",
        "team": "Trackhouse Racing",
        "manufacturer": "Chevrolet"
    },

    2: {
        "name": "Austin Cindric",
        "team": "Team Penske",
        "manufacturer": "Ford"
    },

    3: {
        "name": "Austin Dillon",
        "team": "Richard Childress Racing",
        "manufacturer": "Chevrolet"
    },

    4: {
        "name": "Noah Gragson",
        "team": "Front Row Motorsports",
        "manufacturer": "Ford"
    },

    5: {
        "name": "Kyle Larson",
        "team": "Hendrick Motorsports",
        "manufacturer": "Chevrolet"
    },

    6: {
        "name": "Brad Keselowski",
        "team": "RFK Racing",
        "manufacturer": "Ford"
    },

    7: {
        "name": "Daniel Suarez",
        "team": "Spire Motorsports",
        "manufacturer": "Chevrolet"
    },

    8: {
        "name": "Kyle Busch",
        "team": "Richard Childress Racing",
        "manufacturer": "Chevrolet"
    },

    9: {
        "name": "Chase Elliott",
        "team": "Hendrick Motorsports",
        "manufacturer": "Chevrolet"
    },

    10: {
        "name": "Ty Dillon",
        "team": "Kaulig Racing",
        "manufacturer": "Chevrolet"
    },

    11: {
        "name": "Denny Hamlin",
        "team": "Joe Gibbs Racing",
        "manufacturer": "Toyota"
    },

    12: {
        "name": "Ryan Blaney",
        "team": "Team Penske",
        "manufacturer": "Ford"
    },

    16: {
        "name": "AJ Allmendinger",
        "team": "Kaulig Racing",
        "manufacturer": "Chevrolet"
    },

    17: {
        "name": "Chris Buescher",
        "team": "RFK Racing",
        "manufacturer": "Ford"
    },

    19: {
        "name": "Chase Briscoe",
        "team": "Joe Gibbs Racing",
        "manufacturer": "Toyota"
    },

    20: {
        "name": "Christopher Bell",
        "team": "Joe Gibbs Racing",
        "manufacturer": "Toyota"
    },

    21: {
        "name": "Josh Berry",
        "team": "Wood Brothers Racing",
        "manufacturer": "Ford"
    },

    22: {
        "name": "Joey Logano",
        "team": "Team Penske",
        "manufacturer": "Ford"
    },

    23: {
        "name": "Bubba Wallace",
        "team": "23XI Racing",
        "manufacturer": "Toyota"
    },

    24: {
        "name": "William Byron",
        "team": "Hendrick Motorsports",
        "manufacturer": "Chevrolet"
    },

    34: {
        "name": "Todd Gilliland",
        "team": "Front Row Motorsports",
        "manufacturer": "Ford"
    },

    35: {
        "name": "Riley Herbst",
        "team": "23XI Racing",
        "manufacturer": "Toyota"
    },

    38: {
        "name": "Zane Smith",
        "team": "Front Row Motorsports",
        "manufacturer": "Ford"
    },

    41: {
        "name": "Cole Custer",
        "team": "Haas Factory Team",
        "manufacturer": "Chevrolet"
    },

    42: {
        "name": "John Hunter Nemechek",
        "team": "Legacy Motor Club",
        "manufacturer": "Toyota"
    },

    43: {
        "name": "Erik Jones",
        "team": "Legacy Motor Club",
        "manufacturer": "Toyota"
    },

    45: {
        "name": "Tyler Reddick",
        "team": "23XI Racing",
        "manufacturer": "Toyota"
    },

    47: {
        "name": "Ricky Stenhouse Jr.",
        "team": "HYAK Motorsports",
        "manufacturer": "Chevrolet"
    },

    48: {
        "name": "Alex Bowman",
        "team": "Hendrick Motorsports",
        "manufacturer": "Chevrolet"
    },

    51: {
        "name": "Cody Ware",
        "team": "Rick Ware Racing",
        "manufacturer": "Chevrolet"
    },

    54: {
        "name": "Ty Gibbs",
        "team": "Joe Gibbs Racing",
        "manufacturer": "Toyota"
    },

    60: {
        "name": "Ryan Preece",
        "team": "RFK Racing",
        "manufacturer": "Ford"
    },

    71: {
        "name": "Michael McDowell",
        "team": "Spire Motorsports",
        "manufacturer": "Chevrolet"
    },

    77: {
        "name": "Carson Hocevar",
        "team": "Spire Motorsports",
        "manufacturer": "Chevrolet"
    },

    88: {
        "name": "Connor Zilisch",
        "team": "Trackhouse Racing",
        "manufacturer": "Chevrolet"
    },

    97: {
        "name": "Shane van Gisbergen",
        "team": "Trackhouse Racing",
        "manufacturer": "Chevrolet"
    }
}


# ============================================================
# PART-TIME ENTRIES
# ============================================================

PART_TIME_ROSTER = {

    33: {
        "name": "Austin Hill",
        "team": "Richard Childress Racing",
        "manufacturer": "Chevrolet"
    },

    36: {
        "name": "Chandler Smith",
        "team": "Front Row Motorsports",
        "manufacturer": "Ford"
    },

    40: {
        "name": "Justin Allgaier",
        "team": "JR Motorsports",
        "manufacturer": "Chevrolet"
    },

    44: {
        "name": "JJ Yeley",
        "team": "NY Racing Team",
        "manufacturer": "Chevrolet"
    },

    50: {
        "name": "Burt Myers",
        "team": "Team AmeriVet",
        "manufacturer": "Chevrolet"
    },

    62: {
        "name": "Anthony Alfredo",
        "team": "Beard Motorsports",
        "manufacturer": "Chevrolet"
    },

    67: {
        "name": "Corey Heim",
        "team": "23XI Racing",
        "manufacturer": "Toyota"
    },

    78: {
        "name": "BJ McLeod",
        "team": "Live Fast Motorsports",
        "manufacturer": "Chevrolet"
    },

    84: {
        "name": "Jimmie Johnson",
        "team": "Legacy Motor Club",
        "manufacturer": "Toyota"
    },

    99: {
        "name": "Corey LaJoie",
        "team": "RFK Racing",
        "manufacturer": "Ford"
    }
}


# ============================================================
# COMBINED DRIVER DATABASE
# ============================================================

ALL_DRIVERS = {
    **NASCAR_ROSTER,
    **PART_TIME_ROSTER
}


# ============================================================
# LOOKUP FUNCTIONS
# ============================================================

def normalize_number(number):

    if number is None:
        return None

    value = str(number).strip().lstrip("#")

    if not value.isdigit():
        return None

    return str(int(value))


def valid_car_number(number):

    number = normalize_number(number)

    if number is None:
        return False

    return int(number) in ALL_DRIVERS


def get_driver(number):

    number = normalize_number(number)

    if number is None:
        return None

    return ALL_DRIVERS.get(int(number))


def get_driver_name(number):

    driver = get_driver(number)

    if driver is None:
        return "UNKNOWN"

    return driver["name"]


def get_driver_team(number):

    driver = get_driver(number)

    if driver is None:
        return "UNKNOWN"

    return driver["team"]


def get_driver_manufacturer(number):

    driver = get_driver(number)

    if driver is None:
        return "UNKNOWN"

    return driver["manufacturer"]


def print_roster():

    print()
    print("=" * 65)
    print("RACEVISION AI - NASCAR CUP SERIES ROSTER")
    print("=" * 65)

    for number, driver in sorted(ALL_DRIVERS.items()):

        print(
            f"#{number:<3} "
            f"{driver['name']:<25} "
            f"{driver['team']}"
        )

    print()
    print(f"Regular entries: {len(NASCAR_ROSTER)}")
    print(f"Part-time entries: {len(PART_TIME_ROSTER)}")
    print(f"Total known car numbers: {len(ALL_DRIVERS)}")


if __name__ == "__main__":

    print_roster()
