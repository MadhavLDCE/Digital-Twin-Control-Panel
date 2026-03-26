# Digital Twin with AI-Based Fault Prediction for Industrial Control Panels

This project is a software-only final-year project prototype inspired by industrial control panel operations. It simulates control panel behavior, visualizes component health through a digital twin, predicts fault patterns, and presents analytics in a polished dashboard.

## Features

- Interactive digital twin for main panel sections
- Simulation modes for overload, voltage fluctuation, thermal rise, and fault build-up
- AI-based fault prediction with maintenance recommendations
- Trend graphs for voltage, current, temperature, and load
- Built-in project identity section with student and college details

## Student Details

- Name: MADHAV RAVAL
- Department: Electrical Engineering Department
- College: L.D. College of Engineering

## Run Locally

1. Install dependencies:

```powershell
pip install -r requirements.txt
```

2. Start the app:

```powershell
streamlit run app.py
```

## Suggested Project Title

Digital Twin with AI-Based Fault Prediction for Industrial Control Panels

## Notes

- The application uses synthetic historical data to simulate industrial operating conditions.
- If `scikit-learn` is unavailable, the project still works using a fallback heuristic prediction engine.
