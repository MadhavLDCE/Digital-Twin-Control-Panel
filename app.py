import math
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

try:
    from sklearn.ensemble import RandomForestClassifier
except ImportError:  # pragma: no cover
    RandomForestClassifier = None


st.set_page_config(
    page_title="Digital Twin Control Panel",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)


PROJECT_TITLE = "Digital Twin with AI-Based Fault Prediction for Industrial Control Panels"
AUTHOR = "MADHAV RAVAL"
DEPARTMENT = "Electrical Engineering Department"
COLLEGE = "L.D. College of Engineering"


@dataclass
class PredictionResult:
    label: str
    confidence: float
    severity: str
    recommendation: str
    health_score: int


def inject_styles() -> None:
    st.markdown(
        """
        <style>
        :root {
            --bg: #08111f;
            --panel: #0f1d33;
            --panel-soft: #142845;
            --line: rgba(255,255,255,0.08);
            --text: #e8eef9;
            --muted: #98abc6;
            --accent: #36c2ff;
            --warn: #ffb547;
            --danger: #ff6b6b;
            --good: #32d296;
        }
        .stApp {
            background:
                radial-gradient(circle at top left, rgba(54,194,255,0.16), transparent 28%),
                radial-gradient(circle at top right, rgba(255,181,71,0.12), transparent 24%),
                linear-gradient(180deg, #07101d 0%, #0b1730 100%);
            color: var(--text);
        }
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 1.5rem;
        }
        div[data-testid="stMetric"] {
            background: linear-gradient(180deg, rgba(15,29,51,0.96), rgba(9,19,35,0.96));
            border: 1px solid var(--line);
            padding: 1rem;
            border-radius: 18px;
            box-shadow: 0 14px 32px rgba(0,0,0,0.22);
        }
        .hero-card, .info-card, .panel-card {
            background: linear-gradient(180deg, rgba(15,29,51,0.95), rgba(9,19,35,0.95));
            border: 1px solid var(--line);
            border-radius: 22px;
            padding: 1.2rem 1.4rem;
            box-shadow: 0 18px 36px rgba(0,0,0,0.24);
        }
        .hero-card {
            position: relative;
            overflow: hidden;
            padding: 1.6rem 1.7rem 1.5rem 1.7rem;
            background:
                radial-gradient(circle at top right, rgba(54,194,255,0.18), transparent 25%),
                radial-gradient(circle at bottom left, rgba(255,181,71,0.10), transparent 30%),
                linear-gradient(180deg, rgba(14,31,54,0.98), rgba(8,18,35,0.98));
            animation: heroShift 12s ease-in-out infinite alternate;
        }
        .hero-card::before {
            content: "";
            position: absolute;
            inset: 0;
            background:
                linear-gradient(120deg, rgba(255,255,255,0.04), transparent 28%),
                repeating-linear-gradient(
                    90deg,
                    transparent 0,
                    transparent 44px,
                    rgba(255,255,255,0.025) 44px,
                    rgba(255,255,255,0.025) 45px
                );
            pointer-events: none;
            animation: heroSweep 14s linear infinite;
        }
        .hero-card::after {
            content: "";
            position: absolute;
            width: 34%;
            height: 170%;
            top: -35%;
            left: -12%;
            background: linear-gradient(180deg, rgba(54,194,255,0.16), transparent 68%);
            filter: blur(26px);
            transform: rotate(18deg);
            animation: heroBeam 9s ease-in-out infinite alternate;
            pointer-events: none;
        }
        .hero-card h1, .info-card h3, .panel-card h3 {
            color: var(--text);
        }
        .hero-label {
            position: relative;
            display: inline-flex;
            align-items: center;
            gap: 0.5rem;
            padding: 0.35rem 0.8rem;
            border-radius: 999px;
            background: rgba(54,194,255,0.12);
            border: 1px solid rgba(54,194,255,0.22);
            color: #9fe6ff;
            font-size: 0.78rem;
            letter-spacing: 0.12em;
            text-transform: uppercase;
            margin-bottom: 0.9rem;
        }
        .hero-label::before {
            content: "";
            width: 0.55rem;
            height: 0.55rem;
            border-radius: 50%;
            background: linear-gradient(180deg, #36c2ff, #7be6ff);
            box-shadow: 0 0 18px rgba(54,194,255,0.65);
        }
        .hero-author {
            position: relative;
            font-size: 1.02rem;
            color: #9bd8ff;
            margin-top: -0.1rem;
            margin-bottom: 0.55rem;
            font-weight: 600;
            letter-spacing: 0.06em;
            text-transform: uppercase;
        }
        .hero-meta {
            position: relative;
            display: flex;
            flex-wrap: wrap;
            gap: 0.85rem;
            margin-top: 1rem;
        }
        .hero-meta-chip {
            padding: 0.75rem 0.95rem;
            border-radius: 18px;
            min-width: 150px;
            background: rgba(255,255,255,0.035);
            border: 1px solid rgba(255,255,255,0.08);
        }
        .hero-meta-label {
            color: var(--muted);
            font-size: 0.76rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
        }
        .hero-meta-value {
            color: var(--text);
            font-size: 0.98rem;
            font-weight: 600;
            margin-top: 0.25rem;
        }
        .muted {
            color: var(--muted);
            font-size: 0.95rem;
        }
        .status-pill {
            display: inline-block;
            padding: 0.35rem 0.8rem;
            border-radius: 999px;
            margin-right: 0.55rem;
            margin-top: 0.4rem;
            font-size: 0.82rem;
            font-weight: 600;
            border: 1px solid rgba(255,255,255,0.08);
        }
        .green { background: rgba(50,210,150,0.12); color: #6ff0bc; }
        .amber { background: rgba(255,181,71,0.12); color: #ffd28e; }
        .red { background: rgba(255,107,107,0.12); color: #ff9d9d; }
        .blue { background: rgba(54,194,255,0.12); color: #8ddfff; }
        .twin-grid {
            display: grid;
            grid-template-columns: repeat(3, minmax(120px, 1fr));
            gap: 14px;
            margin-top: 1rem;
        }
        .twin-node {
            border-radius: 18px;
            padding: 1rem;
            min-height: 112px;
            border: 1px solid rgba(255,255,255,0.08);
            background: rgba(255,255,255,0.03);
            transition: transform 220ms ease, box-shadow 220ms ease, border-color 220ms ease, background 220ms ease;
            position: relative;
            overflow: hidden;
        }
        .twin-node::before {
            content: "";
            position: absolute;
            inset: -40%;
            background: radial-gradient(circle, rgba(255,255,255,0.14), transparent 52%);
            opacity: 0;
            transform: scale(0.8);
            transition: opacity 220ms ease, transform 220ms ease;
            pointer-events: none;
        }
        .twin-node:hover {
            transform: translateY(-6px) scale(1.01);
            box-shadow: 0 18px 34px rgba(0,0,0,0.24);
            border-color: rgba(255,255,255,0.14);
        }
        .twin-node:hover::before {
            opacity: 1;
            transform: scale(1);
        }
        .twin-title {
            font-size: 0.88rem;
            color: var(--muted);
            text-transform: uppercase;
            letter-spacing: 0.08em;
        }
        .twin-value {
            font-size: 1.28rem;
            font-weight: 700;
            margin-top: 0.55rem;
            color: var(--text);
        }
        .twin-sub {
            margin-top: 0.35rem;
            color: var(--muted);
            font-size: 0.88rem;
        }
        .section-title {
            margin-top: 0.5rem;
            margin-bottom: 0.65rem;
            font-size: 1.08rem;
            color: var(--text);
        }
        .sidebar-card {
            margin-top: 0.6rem;
            padding: 1rem;
            border-radius: 18px;
            background: linear-gradient(180deg, rgba(16,26,44,0.92), rgba(10,18,33,0.92));
            border: 1px solid rgba(255,255,255,0.08);
            box-shadow: 0 12px 24px rgba(0,0,0,0.22);
        }
        .recommend-card {
            padding: 1rem 1.1rem;
            border-radius: 22px;
            border: 1px solid rgba(255,255,255,0.08);
            background: linear-gradient(180deg, rgba(14,27,46,0.96), rgba(8,18,35,0.96));
            box-shadow: 0 16px 34px rgba(0,0,0,0.24);
            margin-top: 0.9rem;
        }
        .recommend-step {
            display: flex;
            gap: 0.8rem;
            align-items: flex-start;
            padding: 0.7rem 0;
            border-bottom: 1px solid rgba(255,255,255,0.06);
        }
        .recommend-step:last-child {
            border-bottom: none;
            padding-bottom: 0;
        }
        .recommend-index {
            width: 1.6rem;
            height: 1.6rem;
            border-radius: 50%;
            flex: 0 0 auto;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            font-size: 0.8rem;
            font-weight: 700;
            color: #08111f;
            background: linear-gradient(180deg, #8ddfff, #36c2ff);
        }
        .recommend-copy {
            color: var(--muted);
            font-size: 0.9rem;
            line-height: 1.5;
        }
        .alert-dot {
            display: inline-flex;
            width: 0.7rem;
            height: 0.7rem;
            border-radius: 50%;
            margin-right: 0.45rem;
            box-shadow: 0 0 0 rgba(255,255,255,0);
            vertical-align: middle;
        }
        .pulse-green {
            background: #32d296;
            box-shadow: 0 0 0 rgba(50,210,150,0.55);
            animation: pulseGreen 2.4s infinite;
        }
        .pulse-amber {
            background: #ffb547;
            box-shadow: 0 0 0 rgba(255,181,71,0.55);
            animation: pulseAmber 1.8s infinite;
        }
        .pulse-red {
            background: #ff6b6b;
            box-shadow: 0 0 0 rgba(255,107,107,0.65);
            animation: pulseRed 1.35s infinite;
        }
        .info-card, .panel-card, div[data-testid="stMetric"] {
            transition: transform 220ms ease, box-shadow 220ms ease, border-color 220ms ease;
        }
        .info-card:hover, .panel-card:hover, div[data-testid="stMetric"]:hover {
            transform: translateY(-4px);
            box-shadow: 0 22px 42px rgba(0,0,0,0.26);
            border-color: rgba(255,255,255,0.14);
        }
        div[data-testid="stPlotlyChart"] {
            border-radius: 18px;
            animation: chartFloat 5.8s ease-in-out infinite, chartReveal 680ms ease-out;
            transform-origin: center;
        }
        div[data-testid="stPlotlyChart"]:hover {
            transform: translateY(-5px) scale(1.01);
            filter: drop-shadow(0 18px 28px rgba(0,0,0,0.26));
        }
        div[data-testid="stPlotlyChart"] .js-plotly-plot {
            animation: chartGlow 4.8s ease-in-out infinite alternate;
        }
        @keyframes pulseRed {
            0% { box-shadow: 0 0 0 0 rgba(255,107,107,0.55); }
            70% { box-shadow: 0 0 0 12px rgba(255,107,107,0); }
            100% { box-shadow: 0 0 0 0 rgba(255,107,107,0); }
        }
        @keyframes pulseAmber {
            0% { box-shadow: 0 0 0 0 rgba(255,181,71,0.48); }
            70% { box-shadow: 0 0 0 11px rgba(255,181,71,0); }
            100% { box-shadow: 0 0 0 0 rgba(255,181,71,0); }
        }
        @keyframes pulseGreen {
            0% { box-shadow: 0 0 0 0 rgba(50,210,150,0.42); }
            70% { box-shadow: 0 0 0 10px rgba(50,210,150,0); }
            100% { box-shadow: 0 0 0 0 rgba(50,210,150,0); }
        }
        @keyframes heroShift {
            0% { background-position: 0% 0%, 100% 100%, 50% 50%; }
            100% { background-position: 12% 10%, 88% 78%, 50% 50%; }
        }
        @keyframes heroSweep {
            0% { transform: translateX(-2%); opacity: 0.5; }
            50% { opacity: 0.9; }
            100% { transform: translateX(2%); opacity: 0.55; }
        }
        @keyframes heroBeam {
            0% { transform: translateX(0) rotate(18deg); opacity: 0.35; }
            100% { transform: translateX(155%) rotate(18deg); opacity: 0.7; }
        }
        @keyframes chartFloat {
            0% { transform: translateY(0px); }
            50% { transform: translateY(-3px); }
            100% { transform: translateY(0px); }
        }
        @keyframes chartReveal {
            0% { opacity: 0; transform: translateY(12px) scale(0.98); }
            100% { opacity: 1; transform: translateY(0) scale(1); }
        }
        @keyframes chartGlow {
            0% { filter: saturate(0.96) brightness(0.98); }
            100% { filter: saturate(1.08) brightness(1.03); }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def generate_historical_data(seed: int = 42, periods: int = 48) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    time_index = pd.date_range(end=pd.Timestamp.now().floor("h"), periods=periods, freq="h")
    voltage = rng.normal(415, 8, periods)
    current = rng.normal(82, 11, periods)
    temp = rng.normal(36, 4.5, periods)
    humidity = rng.normal(58, 7, periods)
    load_pct = np.clip(rng.normal(68, 14, periods), 25, 100)
    trips = rng.poisson(0.2, periods)

    for idx in range(periods - 10, periods - 4):
        current[idx] += rng.uniform(14, 24)
        temp[idx] += rng.uniform(6, 12)
        load_pct[idx] = min(100, load_pct[idx] + rng.uniform(10, 18))

    return pd.DataFrame(
        {
            "timestamp": time_index,
            "voltage": voltage.round(1),
            "current": current.round(1),
            "temperature": temp.round(1),
            "humidity": humidity.round(1),
            "load_pct": load_pct.round(1),
            "trip_events": trips,
        }
    )


def train_model(data: pd.DataFrame):
    feature_df = data.copy()
    feature_df["fault_label"] = np.where(
        (feature_df["temperature"] > 42)
        | (feature_df["current"] > 100)
        | (feature_df["load_pct"] > 88)
        | ((feature_df["voltage"] < 395) | (feature_df["voltage"] > 435)),
        1,
        0,
    )

    if RandomForestClassifier is None:
        return None

    model = RandomForestClassifier(n_estimators=120, max_depth=6, random_state=7)
    model.fit(
        feature_df[["voltage", "current", "temperature", "humidity", "load_pct", "trip_events"]],
        feature_df["fault_label"],
    )
    return model


def heuristic_prediction(inputs: dict) -> PredictionResult:
    overload_score = max(0, inputs["load_pct"] - 70) * 0.55
    thermal_score = max(0, inputs["temperature"] - 34) * 2.2
    current_score = max(0, inputs["current"] - 80) * 0.75
    voltage_score = abs(inputs["voltage"] - 415) * 0.45
    trip_score = inputs["trip_events"] * 9
    humidity_score = max(0, inputs["humidity"] - 65) * 0.5

    risk = min(99, overload_score + thermal_score + current_score + voltage_score + trip_score + humidity_score)
    health = max(8, int(100 - risk))

    if risk >= 75:
        return PredictionResult(
            label="Relay Overheating Risk",
            confidence=risk / 100,
            severity="Critical",
            recommendation="Reduce feeder loading, inspect thermal ventilation, and schedule relay section maintenance.",
            health_score=health,
        )
    if risk >= 50:
        return PredictionResult(
            label="Overload and Insulation Stress",
            confidence=risk / 100,
            severity="Warning",
            recommendation="Balance the load across feeders and monitor breaker stress for the next operating cycle.",
            health_score=health,
        )
    return PredictionResult(
        label="Normal Operating Condition",
        confidence=max(0.58, 1 - (risk / 120)),
        severity="Stable",
        recommendation="Continue monitoring. Current operating behavior is within the preferred safety margin.",
        health_score=health,
    )


def predict_fault(model, inputs: dict) -> PredictionResult:
    base_result = heuristic_prediction(inputs)
    if model is None:
        return base_result

    features = pd.DataFrame(
        [
            {
                "voltage": inputs["voltage"],
                "current": inputs["current"],
                "temperature": inputs["temperature"],
                "humidity": inputs["humidity"],
                "load_pct": inputs["load_pct"],
                "trip_events": inputs["trip_events"],
            }
        ]
    )

    probabilities = model.predict_proba(features)[0]
    fault_probability = float(probabilities[1])

    if fault_probability >= 0.72:
        return PredictionResult(
            label="Imminent Fault Pattern Detected",
            confidence=fault_probability,
            severity="Critical",
            recommendation="Immediate inspection of relay, breaker, and heat concentration points is recommended.",
            health_score=max(5, int(100 - fault_probability * 100)),
        )
    if fault_probability >= 0.45:
        return PredictionResult(
            label="Developing Fault Pattern",
            confidence=fault_probability,
            severity="Warning",
            recommendation="Observe loading trend, cooling flow, and recent trip history before the next duty cycle.",
            health_score=max(18, int(100 - fault_probability * 85)),
        )
    return base_result


def build_digital_twin(inputs: dict, prediction: PredictionResult) -> None:
    def status_class(score: float) -> str:
        if score >= 80:
            return "green"
        if score >= 55:
            return "amber"
        return "red"

    def pulse_class(score: float) -> str:
        if score >= 80:
            return "pulse-green"
        if score >= 55:
            return "pulse-amber"
        return "pulse-red"

    breaker_health = max(20, 100 - (abs(inputs["voltage"] - 415) * 1.2 + inputs["trip_events"] * 12))
    relay_health = max(18, 100 - ((inputs["temperature"] - 30) * 2.4 + max(0, inputs["current"] - 82) * 1.1))
    feeder_health = max(16, 100 - ((inputs["load_pct"] - 60) * 1.3 + inputs["trip_events"] * 10))
    environment_health = max(22, 100 - (max(0, inputs["humidity"] - 55) * 1.1 + max(0, inputs["temperature"] - 32) * 2.1))
    busbar_health = max(15, 100 - (abs(inputs["current"] - 80) * 1.0 + max(0, inputs["temperature"] - 33) * 2.0))
    main_incomer_health = prediction.health_score

    twin_html = f"""
    <div class="panel-card">
        <h3>Digital Twin Panel View</h3>
        <div class="muted">A software twin of an industrial control panel with section-wise operating intelligence.</div>
        <div class="twin-grid">
            <div class="twin-node {status_class(main_incomer_health)}">
                <div class="twin-title">Main Incomer</div>
                <div class="twin-sub"><span class="alert-dot {pulse_class(main_incomer_health)}"></span>Live status</div>
                <div class="twin-value">{main_incomer_health:.0f}%</div>
                <div class="twin-sub">Overall panel intake condition</div>
            </div>
            <div class="twin-node {status_class(breaker_health)}">
                <div class="twin-title">MCCB / Breaker</div>
                <div class="twin-sub"><span class="alert-dot {pulse_class(breaker_health)}"></span>Live status</div>
                <div class="twin-value">{breaker_health:.0f}%</div>
                <div class="twin-sub">Trip sensitivity and voltage stress</div>
            </div>
            <div class="twin-node {status_class(relay_health)}">
                <div class="twin-title">Relay Section</div>
                <div class="twin-sub"><span class="alert-dot {pulse_class(relay_health)}"></span>Live status</div>
                <div class="twin-value">{relay_health:.0f}%</div>
                <div class="twin-sub">Thermal and switching endurance</div>
            </div>
            <div class="twin-node {status_class(busbar_health)}">
                <div class="twin-title">Busbar</div>
                <div class="twin-sub"><span class="alert-dot {pulse_class(busbar_health)}"></span>Live status</div>
                <div class="twin-value">{busbar_health:.0f}%</div>
                <div class="twin-sub">Current flow stability</div>
            </div>
            <div class="twin-node {status_class(feeder_health)}">
                <div class="twin-title">Feeder Network</div>
                <div class="twin-sub"><span class="alert-dot {pulse_class(feeder_health)}"></span>Live status</div>
                <div class="twin-value">{feeder_health:.0f}%</div>
                <div class="twin-sub">Load sharing and overload pattern</div>
            </div>
            <div class="twin-node {status_class(environment_health)}">
                <div class="twin-title">Panel Environment</div>
                <div class="twin-sub"><span class="alert-dot {pulse_class(environment_health)}"></span>Live status</div>
                <div class="twin-value">{environment_health:.0f}%</div>
                <div class="twin-sub">Humidity and enclosure heat condition</div>
            </div>
        </div>
    </div>
    """
    st.markdown(twin_html, unsafe_allow_html=True)


def create_line_chart(data: pd.DataFrame, x: str, y: str, color: str, title: str):
    fig = px.line(data, x=x, y=y, markers=True, title=title)
    fig.update_traces(line=dict(color=color, width=3), marker=dict(size=6))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#dfe9f7"),
        margin=dict(l=15, r=15, t=48, b=12),
        title=dict(font=dict(size=18)),
        xaxis_title="",
        yaxis_title="",
        transition=dict(duration=700, easing="cubic-in-out"),
    )
    return fig


def create_gauge(title: str, value: int, color: str):
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=value,
            title={"text": title},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": color},
                "bgcolor": "rgba(255,255,255,0.03)",
                "steps": [
                    {"range": [0, 50], "color": "rgba(255,107,107,0.18)"},
                    {"range": [50, 80], "color": "rgba(255,181,71,0.16)"},
                    {"range": [80, 100], "color": "rgba(50,210,150,0.16)"},
                ],
            },
        )
    )
    fig.update_layout(
        height=280,
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#dfe9f7"),
        margin=dict(l=16, r=16, t=54, b=16),
        transition=dict(duration=700, easing="cubic-in-out"),
    )
    return fig


def create_mini_donut(value: int, color: str):
    fig = go.Figure(
        go.Pie(
            values=[value, max(0, 100 - value)],
            hole=0.72,
            sort=False,
            textinfo="none",
            marker=dict(colors=[color, "rgba(255,255,255,0.08)"]),
        )
    )
    fig.add_annotation(
        text=f"{value}%",
        x=0.5,
        y=0.5,
        showarrow=False,
        font=dict(size=22, color="#e8eef9"),
    )
    fig.update_layout(
        height=250,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=4, r=4, t=12, b=12),
        showlegend=False,
        transition=dict(duration=700, easing="cubic-in-out"),
    )
    return fig


def ease_out_cubic(progress: float) -> float:
    return 1 - pow(1 - progress, 3)


def create_risk_breakdown_chart(fault_probability: int):
    fig = px.bar(
        pd.DataFrame(
            {
                "Category": ["Fault Probability", "Safety Margin"],
                "Score": [fault_probability, max(0, 100 - fault_probability)],
            }
        ),
        x="Category",
        y="Score",
        color="Category",
        color_discrete_sequence=["#ff6b6b", "#32d296"],
        title="Risk Breakdown",
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#dfe9f7"),
        showlegend=False,
        margin=dict(l=12, r=12, t=48, b=16),
        transition=dict(duration=700, easing="cubic-in-out"),
    )
    return fig


def recommendation_pills(prediction: PredictionResult, simulated_mode: str) -> None:
    severity_class = {"Stable": "green", "Warning": "amber", "Critical": "red"}[prediction.severity]
    st.markdown(
        f"""
        <div class="info-card">
            <h3>AI Fault Assessment</h3>
            <span class="status-pill {severity_class}">{prediction.severity}</span>
            <span class="status-pill blue">{simulated_mode}</span>
            <span class="status-pill amber">Confidence {prediction.confidence * 100:.1f}%</span>
            <div class="section-title">{prediction.label}</div>
            <div class="muted">{prediction.recommendation}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def maintenance_recommendation_panel(prediction: PredictionResult, inputs: dict) -> None:
    actions = [
        "Inspect breaker and relay operation under the present electrical loading condition.",
        f"Review thermal management because panel temperature is currently {inputs['temperature']} deg C.",
        f"Monitor load balance and feeder sharing while utilization remains at {inputs['load_pct']}%.",
    ]
    if prediction.severity == "Critical":
        actions = [
            "Schedule immediate inspection of relay, breaker, and feeder stress points.",
            "Reduce loading or isolate the affected section before the next duty cycle.",
            "Review recent trip patterns and verify enclosure cooling performance.",
        ]
    elif prediction.severity == "Warning":
        actions = [
            "Plan preventive maintenance for stressed sections before the next heavy-load cycle.",
            "Check voltage stability and relay performance for developing abnormal behavior.",
            "Track thermal rise and load distribution to avoid escalation into a critical state.",
        ]

    steps_markup = "".join(
        f"""
        <div class="recommend-step">
            <div class="recommend-index">{idx}</div>
            <div class="recommend-copy">{copy}</div>
        </div>
        """
        for idx, copy in enumerate(actions, start=1)
    )
    st.markdown(
        f"""
        <div class="recommend-card">
            <h3>Maintenance Recommendation Panel</h3>
            <div class="muted">Recommended operator actions based on the current simulated panel condition.</div>
            {steps_markup}
        </div>
        """,
        unsafe_allow_html=True,
    )


def build_report_text(prediction: PredictionResult, simulated_mode: str, inputs: dict) -> str:
    return f"""Project Title: {PROJECT_TITLE}
Developed By: {AUTHOR}
Department: {DEPARTMENT}
College: {COLLEGE}

Scenario: {simulated_mode}
Predicted Condition: {prediction.label}
Severity: {prediction.severity}
Confidence: {prediction.confidence * 100:.1f}%
Panel Health Score: {prediction.health_score}%

Operating Snapshot
- Voltage: {inputs['voltage']} V
- Current: {inputs['current']} A
- Temperature: {inputs['temperature']} deg C
- Humidity: {inputs['humidity']} %
- Load Utilization: {inputs['load_pct']} %
- Trip Events: {inputs['trip_events']}

Recommendation
{prediction.recommendation}
"""


inject_styles()

historical_df = generate_historical_data()
model = train_model(historical_df)

with st.sidebar:
    st.markdown("### Simulation Controls")
    simulation_mode = st.selectbox(
        "Scenario",
        ["Normal Operation", "Voltage Fluctuation", "Overload Stress", "Thermal Rise", "Critical Fault Build-up"],
    )
    voltage = st.slider("Voltage (V)", 360, 470, 415)
    current = st.slider("Current (A)", 30, 150, 82)
    temperature = st.slider("Temperature (°C)", 22, 70, 36)
    humidity = st.slider("Humidity (%)", 30, 90, 58)
    load_pct = st.slider("Load (%)", 10, 100, 68)
    trip_events = st.slider("Trip Events", 0, 8, 1)

    st.markdown("### Project Info")
    st.markdown(
        f"""
        <div class="sidebar-card">
            <div><strong>Name:</strong> {AUTHOR}</div>
            <div><strong>Department:</strong> {DEPARTMENT}</div>
            <div><strong>College:</strong> {COLLEGE}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

scenario_adjustments = {
    "Normal Operation": dict(voltage=0, current=0, temperature=0, load_pct=0, trip_events=0),
    "Voltage Fluctuation": dict(voltage=-17, current=6, temperature=2, load_pct=4, trip_events=1),
    "Overload Stress": dict(voltage=-5, current=20, temperature=7, load_pct=18, trip_events=2),
    "Thermal Rise": dict(voltage=-2, current=8, temperature=14, load_pct=9, trip_events=1),
    "Critical Fault Build-up": dict(voltage=-22, current=28, temperature=18, load_pct=24, trip_events=3),
}

selected_adjustment = scenario_adjustments[simulation_mode]
inputs = {
    "voltage": voltage + selected_adjustment["voltage"],
    "current": current + selected_adjustment["current"],
    "temperature": temperature + selected_adjustment["temperature"],
    "humidity": humidity,
    "load_pct": min(100, load_pct + selected_adjustment["load_pct"]),
    "trip_events": min(8, trip_events + selected_adjustment["trip_events"]),
}
prediction = predict_fault(model, inputs)

hero_col, badge_col = st.columns([3.2, 1.2])
with hero_col:
    st.markdown(
        f"""
        <div class="hero-card">
            <div class="hero-label">Industrial Intelligence Platform</div>
            <h1>{PROJECT_TITLE}</h1>
            <div class="hero-author">Developed by {AUTHOR}</div>
            <div class="muted">
                Software platform for virtual panel intelligence, operating simulation,
                fault prediction, and maintenance decision support.
            </div>
            <div class="hero-meta">
                <div class="hero-meta-chip">
                    <div class="hero-meta-label">Department</div>
                    <div class="hero-meta-value">{DEPARTMENT}</div>
                </div>
                <div class="hero-meta-chip">
                    <div class="hero-meta-label">College</div>
                    <div class="hero-meta-value">{COLLEGE}</div>
                </div>
            </div>
            <div style="margin-top: 0.8rem;">
                <span class="status-pill blue">Digital Twin</span>
                <span class="status-pill amber">Predictive Analytics</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with badge_col:
    st.plotly_chart(create_gauge("Panel Health Score", prediction.health_score, "#36c2ff"), use_container_width=True)
    st.download_button(
        "Download Analysis",
        data=build_report_text(prediction, simulation_mode, inputs),
        file_name="digital_twin_panel_report.txt",
        mime="text/plain",
        use_container_width=True,
    )

metric_cols = st.columns(4)
metric_cols[0].metric("Voltage", f"{inputs['voltage']} V", delta=f"{inputs['voltage'] - 415:+.0f} V")
metric_cols[1].metric("Current", f"{inputs['current']} A", delta=f"{inputs['current'] - 82:+.0f} A")
metric_cols[2].metric("Temperature", f"{inputs['temperature']} °C", delta=f"{inputs['temperature'] - 36:+.0f} °C")
metric_cols[3].metric("Load Utilization", f"{inputs['load_pct']} %", delta=f"{inputs['load_pct'] - 68:+.0f} %")

left_col, right_col = st.columns([1.65, 1])
with left_col:
    build_digital_twin(inputs, prediction)
    st.markdown("### Quick Risk Indicators")
    mini_chart_cols = st.columns([1, 1, 1], gap="small")
    thermal_stress = min(100, max(8, int(((inputs["temperature"] - 22) / 48) * 100)))
    mini_charts = [
        ("Fault Probability", int(round(prediction.confidence * 100)), "#ff6b6b"),
        ("Safety Margin", max(0, 100 - int(round(prediction.confidence * 100))), "#32d296"),
        ("Thermal Stress", thermal_stress, "#ffb547"),
    ]
    donut_placeholders = [col.empty() for col in mini_chart_cols]
    donut_label_placeholders = [col.empty() for col in mini_chart_cols]
    for label_placeholder, (label, _, _) in zip(donut_label_placeholders, mini_charts):
        label_placeholder.markdown(
            f"<div style='text-align:center; color:#98abc6; font-size:0.95rem; margin-top:-0.35rem;'>{label}</div>",
            unsafe_allow_html=True,
        )
with right_col:
    recommendation_pills(prediction, simulation_mode)
    maintenance_recommendation_panel(prediction, inputs)
    fault_prob = int(round(prediction.confidence * 100))
    bar_placeholder = st.empty()

animation_steps = 14
for step in range(1, animation_steps + 1):
    progress = ease_out_cubic(step / animation_steps)
    for placeholder, (_, value, color) in zip(donut_placeholders, mini_charts):
        animated_value = max(1, int(round(value * progress)))
        placeholder.plotly_chart(
            create_mini_donut(animated_value, color),
            use_container_width=True,
            key=f"mini-donut-{color}-{step}",
        )
    animated_fault_prob = max(1, int(round(fault_prob * progress)))
    bar_placeholder.plotly_chart(
        create_risk_breakdown_chart(animated_fault_prob),
        use_container_width=True,
        key=f"risk-breakdown-{step}",
    )
    time.sleep(0.03)

chart_tabs = st.tabs(["Trends", "Simulation Analytics", "Project Summary"])

with chart_tabs[0]:
    trend_df = historical_df.copy()
    latest_row = {
        "timestamp": pd.Timestamp.now(),
        "voltage": inputs["voltage"],
        "current": inputs["current"],
        "temperature": inputs["temperature"],
        "humidity": inputs["humidity"],
        "load_pct": inputs["load_pct"],
        "trip_events": inputs["trip_events"],
    }
    trend_df = pd.concat([trend_df, pd.DataFrame([latest_row])], ignore_index=True)

    c1, c2 = st.columns(2)
    c1.plotly_chart(
        create_line_chart(trend_df.tail(18), "timestamp", "voltage", "#36c2ff", "Voltage Trend"),
        use_container_width=True,
    )
    c2.plotly_chart(
        create_line_chart(trend_df.tail(18), "timestamp", "current", "#ffb547", "Current Trend"),
        use_container_width=True,
    )
    c3, c4 = st.columns(2)
    c3.plotly_chart(
        create_line_chart(trend_df.tail(18), "timestamp", "temperature", "#ff6b6b", "Temperature Trend"),
        use_container_width=True,
    )
    c4.plotly_chart(
        create_line_chart(trend_df.tail(18), "timestamp", "load_pct", "#32d296", "Load Utilization Trend"),
        use_container_width=True,
    )

with chart_tabs[1]:
    analytics_col1, analytics_col2 = st.columns([1.2, 1])
    with analytics_col1:
        health_components = pd.DataFrame(
            {
                "Component": ["Breaker", "Relay", "Busbar", "Feeder", "Environment"],
                "Health": [
                    max(20, 100 - abs(inputs["voltage"] - 415) * 1.2),
                    max(18, 100 - (inputs["temperature"] - 30) * 2.4),
                    max(15, 100 - abs(inputs["current"] - 80) * 1.0),
                    max(16, 100 - (inputs["load_pct"] - 60) * 1.3),
                    max(22, 100 - max(0, inputs["humidity"] - 55) * 1.2),
                ],
            }
        )
        comp_fig = px.bar(
            health_components,
            x="Component",
            y="Health",
            color="Health",
            color_continuous_scale=["#ff6b6b", "#ffb547", "#32d296"],
            title="Component Health Comparison",
        )
        comp_fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#dfe9f7"),
            margin=dict(l=12, r=12, t=48, b=16),
            transition=dict(duration=700, easing="cubic-in-out"),
        )
        st.plotly_chart(comp_fig, use_container_width=True)

    with analytics_col2:
        pie_fig = px.pie(
            pd.DataFrame(
                {
                    "Type": ["Thermal", "Voltage", "Load", "Trips"],
                    "Weight": [
                        max(10, (inputs["temperature"] - 22) * 2),
                        max(10, abs(inputs["voltage"] - 415) * 1.5),
                        max(10, inputs["load_pct"]),
                        max(10, inputs["trip_events"] * 14),
                    ],
                }
            ),
            names="Type",
            values="Weight",
            hole=0.55,
            color_discrete_sequence=["#ff6b6b", "#36c2ff", "#ffb547", "#32d296"],
            title="Fault Influence Distribution",
        )
        pie_fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#dfe9f7"),
            margin=dict(l=12, r=12, t=48, b=16),
            transition=dict(duration=700, easing="cubic-in-out"),
        )
        st.plotly_chart(pie_fig, use_container_width=True)

    report_df = pd.DataFrame(
        [
            ("Scenario", simulation_mode),
            ("Predicted Condition", prediction.label),
            ("Risk Confidence", f"{prediction.confidence * 100:.1f}%"),
            ("Severity", prediction.severity),
            ("Recommended Action", prediction.recommendation),
        ],
        columns=["Field", "Observation"],
    )
    st.dataframe(report_df, use_container_width=True, hide_index=True)

with chart_tabs[2]:
    st.markdown(
        """
        <div class="panel-card">
            <h3>Why This Project Stands Out</h3>
            <div class="muted">
                This project creates a software-only digital twin of an industrial control panel and combines
                simulation, trend analytics, and intelligent fault prediction in one demo-ready platform.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    summary_cols = st.columns(3)
    summary_cols[0].markdown(
        """
        **Core Modules**

        - Interactive digital twin
        - Scenario-based simulation
        - AI fault prediction
        - Trend graphs and reports
        """
    )
    summary_cols[1].markdown(
        """
        **Industrial Relevance**

        - Control panel health visibility
        - Early warning support
        - Predictive maintenance logic
        - Power and thermal risk tracking
        """
    )
    summary_cols[2].markdown(
        f"""
        **Project Identity**

        - Developed by: {AUTHOR}
        - Department: {DEPARTMENT}
        - College: {COLLEGE}
        """
    )

st.caption(f"Developed by {AUTHOR} | {DEPARTMENT} | {COLLEGE}")
