# GoldenHour Trauma Dispatch

A real-time emergency trauma dispatch and routing dashboard built with **Streamlit**, **SQLite**, and **PyDeck**. It connects eCall crash telemetry, region-scoped nearest-hospital ETA routing, live ER capacity tracking, green-corridor control, and CV-powered road hazard severity scoring.

## Features

* **Ambulance & eCall Triage:** Simulates crash coordinates (preset Chennai corridors or custom lat/lon), computes nearest-hospital ETAs, supports optional `goldenhour.db` read-only lookup, and logs eCall cases with green-corridor flags.
* **Hospital ER Console:** Manages ICU bed availability, ER status (`Ready`, `Busy`, `Divert`), and capabilities, with automatic accommodation checks and case accept/reroute actions.
* **Central Command (108):** Displays escalated severe-hazard alerts and a live auto-refreshing PyDeck map with optional ambulance drift simulation.
* **Highways & Municipality:** Logs road hazards and closures driven by a trained CV/MCV model (`.pt`, `.pth`, `.onnx`, `.pkl`, `.joblib`) or manual override. Severe hazards trigger automatic road closures and 108 escalations.
* **CV Model Registry (Sidebar):** Upload, persist, and switch between trained models in `models/`.

## Project Structure

```text
├── app.py              # Main Streamlit application
├── database.py         # SQLite persistence & read-only hospital lookup
├── map_layer.py        # PyDeck map builder & hospital ranking
|
├── scoring.py          # Hazard severity scoring & thresholds
├── requirements.txt    # Python dependencies
├── .gitignore
└── README.md
