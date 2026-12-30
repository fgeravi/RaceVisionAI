# RaceVisionAI

**Computer Vision & Driver Intelligence for NASCAR Racing**

RaceVisionAI is a Python-based computer vision system that observes racing footage, identifies vehicles, tracks driver movements, and analyzes racing decisions.

The system operates independently of the RaceVision simulator, using visual information rather than simulator telemetry.

## Features

- Real-time vehicle detection using OpenCV
- NASCAR car-number recognition with OCR
- Persistent vehicle and driver tracking
- Track and lane calibration
- Pit entry and exit detection
- Occlusion handling and identity protection
- Driver behavior analysis
- SQLite database
- Live tracking dashboard

## Technologies

Python, OpenCV, Tesseract OCR, NumPy, MSS, and SQLite.

## Installation

Clone the repository:

    git clone https://github.com/fgeravi/RaceVisionAI.git
    cd RaceVisionAI

Create a virtual environment:

    python3 -m venv .venv
    source .venv/bin/activate

Install dependencies:

    pip install -r requirements.txt

Install Tesseract OCR separately if needed.

Run the application:

    python3 main.py

## Controls

| Key | Action |
|-----|--------|
| L | Toggle track calibration overlay |
| D | Save OCR debug images |
| 1–3 | Assign selected vehicle to team slot |
| Q | Quit |

## Current Version

**V0.7 — Identity Guard**

Focuses on maintaining vehicle identities through temporary tracking interruptions, pit stops, and overlapping traffic.

## Roadmap

- Improved stationary vehicle detection
- More reliable OCR recognition
- Advanced multi-object tracking
- Driver decision history
- Probability-based movement prediction
- Racing strategy analysis

## Goal

Build an independent computer vision system capable of recognizing NASCAR drivers, learning their racing behavior, and predicting their future decisions using video footage.

---

RaceVisionAI | Racing Intelligence Through Computer Vision
