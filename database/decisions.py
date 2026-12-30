"""
RaceVisionAI - Driver Decision Database

Stores:
- Driver identities
- Observed movement decisions
- Interactions with other cars

Each observation belongs to a capture session.

No simulator telemetry is accessed.
"""

import sqlite3
from datetime import datetime
from pathlib import Path


DATABASE_PATH = Path("database/racevision_ai.sqlite3")


class DecisionDatabase:

    def __init__(self):

        DATABASE_PATH.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        self.connection = sqlite3.connect(
            DATABASE_PATH
        )

        self.connection.execute("""
            CREATE TABLE IF NOT EXISTS drivers (
                session_id TEXT,
                track_id INTEGER,
                car_number TEXT,
                driver_name TEXT,
                identity_source TEXT,
                team_car INTEGER DEFAULT 0,
                first_seen TEXT,
                last_seen TEXT,
                PRIMARY KEY(session_id, track_id)
            )
        """)

        self.connection.execute("""
            CREATE TABLE IF NOT EXISTS decisions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT,
                timestamp TEXT,
                track_id INTEGER,
                car_number TEXT,
                driver_name TEXT,
                decision TEXT,
                target_track_id INTEGER,
                target_car_number TEXT,
                x REAL,
                y REAL,
                velocity_x REAL,
                velocity_y REAL
            )
        """)

        self.connection.execute("""
            CREATE TABLE IF NOT EXISTS observations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT,
                timestamp TEXT,
                track_id INTEGER,
                car_number TEXT,
                x REAL,
                y REAL,
                velocity_x REAL,
                velocity_y REAL
            )
        """)

        self.connection.commit()

    def save_driver(
        self,
        session_id,
        track,
        team_car=False
    ):

        timestamp = datetime.now().isoformat()

        self.connection.execute("""
            INSERT INTO drivers (
                session_id,
                track_id,
                car_number,
                driver_name,
                identity_source,
                team_car,
                first_seen,
                last_seen
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)

            ON CONFLICT(session_id, track_id)
            DO UPDATE SET
                car_number=excluded.car_number,
                driver_name=excluded.driver_name,
                identity_source=excluded.identity_source,
                team_car=excluded.team_car,
                last_seen=excluded.last_seen
        """, (
            session_id,
            track.id,
            track.car_number,
            track.driver_name,
            track.identity_source,
            int(team_car),
            timestamp,
            timestamp
        ))

    def save_observation(self, session_id, track):

        self.connection.execute("""
            INSERT INTO observations (
                session_id,
                timestamp,
                track_id,
                car_number,
                x,
                y,
                velocity_x,
                velocity_y
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            session_id,
            datetime.now().isoformat(),
            track.id,
            track.car_number,
            track.x,
            track.y,
            track.vx,
            track.vy
        ))

    def save_decision(
        self,
        session_id,
        track,
        decision,
        target=None
    ):

        self.connection.execute("""
            INSERT INTO decisions (
                session_id,
                timestamp,
                track_id,
                car_number,
                driver_name,
                decision,
                target_track_id,
                target_car_number,
                x,
                y,
                velocity_x,
                velocity_y
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            session_id,
            datetime.now().isoformat(),
            track.id,
            track.car_number,
            track.driver_name,
            decision,
            target.id if target else None,
            target.car_number if target else None,
            track.x,
            track.y,
            track.vx,
            track.vy
        ))

    def get_decisions(self, session_id, track_id, limit=8):

        cursor = self.connection.execute("""
            SELECT decision, timestamp
            FROM decisions
            WHERE session_id=? AND track_id=?
            ORDER BY id DESC
            LIMIT ?
        """, (session_id, track_id, limit))

        return cursor.fetchall()

    def get_decision_count(self, session_id, track_id):

        cursor = self.connection.execute("""
            SELECT COUNT(*)
            FROM decisions
            WHERE session_id=? AND track_id=?
        """, (session_id, track_id))

        return cursor.fetchone()[0]

    def commit(self):
        self.connection.commit()

    def close(self):
        self.connection.commit()
        self.connection.close()
