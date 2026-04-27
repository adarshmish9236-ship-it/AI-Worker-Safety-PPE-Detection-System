import streamlit as st
import pandas as pd
from datetime import datetime
import time

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Safety Monitoring Dashboard",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- INITIALIZE SESSION STATE ---
if "logs" not in st.session_state:
    st.session_state.logs = []
if "total_violations" not in st.session_state:
    st.session_state.total_violations = 0
if "run" not in st.session_state:
    st.session_state.run = False

# --- CUSTOM CSS ---
def load_css():
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .stApp {
        background-color: #0f172a;
    }

    /* ── Metric Cards ── */
    .metric-card {
        background: linear-gradient(135deg, #1e293b 0%, #1e293b 100%);
        border-radius: 14px;
        padding: 22px 26px;
        box-shadow: 0 4px 20px rgba(0,0,0,0.3);
        text-align: left;
        border-top: 4px solid #3b82f6;
        margin-bottom: 16px;
        transition: transform 0.2s, box-shadow 0.2s;
    }
    .metric-card:hover {
        transform: translateY(-3px);
        box-shadow: 0 8px 28px rgba(0,0,0,0.4);
    }
    .metric-card.success { border-top-color: #22c55e; }
    .metric-card.danger  { border-top-color: #ef4444; }
    .metric-card.warning { border-top-color: #f59e0b; }

    .metric-value {
        font-size: 2.8rem;
        font-weight: 800;
        color: #f1f5f9;
        margin: 6px 0 2px;
        line-height: 1;
    }
    .metric-label {
        font-size: 0.8rem;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        font-weight: 600;
    }
    .metric-sub {
        font-size: 0.78rem;
        color: #64748b;
        margin-top: 4px;
    }

    /* ── Worker Cards (alerts panel) ── */
    .worker-card {
        border-radius: 10px;
        padding: 12px 16px;
        margin-bottom: 10px;
        border-left: 5px solid #22c55e;
        background: #1e293b;
        animation: slideIn 0.3s ease-out;
    }
    .worker-card.violation {
        border-left-color: #ef4444;
        background: #1e1a1a;
    }
    .worker-card.falling {
        border-left-color: #ff0000;
        background: #2a0000;
        animation: slideIn 0.3s ease-out, flashCard 1.2s infinite;
    }

    @keyframes slideIn {
        from { opacity: 0; transform: translateX(16px); }
        to   { opacity: 1; transform: translateX(0); }
    }
    @keyframes flashCard {
        0%, 100% { box-shadow: 0 0 0px rgba(255,0,0,0); }
        50%       { box-shadow: 0 0 18px rgba(255,0,0,0.7); }
    }

    .worker-name {
        font-size: 0.95rem;
        font-weight: 700;
        color: #f1f5f9;
    }
    .worker-status-ok   { color: #22c55e; font-weight: 700; }
    .worker-status-warn { color: #ef4444; font-weight: 700; }
    .worker-status-fall { color: #ff4444; font-weight: 800; font-size: 1rem; }
    .worker-detail {
        font-size: 0.78rem;
        color: #94a3b8;
        margin-top: 4px;
    }
    .badge {
        display: inline-block;
        padding: 2px 8px;
        border-radius: 999px;
        font-size: 0.72rem;
        font-weight: 700;
        margin: 3px 2px 0 0;
    }
    .badge-ok      { background:#14532d; color:#86efac; }
    .badge-missing { background:#450a0a; color:#fca5a5; }
    .badge-fall    { background:#7f1d1d; color:#fff; }
    .badge-zone    { background:#431407; color:#fdba74; }

    /* ── Section headers ── */
    h3 {
        color: #e2e8f0 !important;
    }
    </style>
    """, unsafe_allow_html=True)

load_css()

# --- BACKEND INTEGRATION ---
import requests
from requests.exceptions import RequestException

backend_url = "http://127.0.0.1:8000"

# Fetch Initial Config from Backend
try:
    config_resp = requests.get(f"{backend_url}/config/roster", timeout=2)
    if config_resp.status_code == 200:
        backend_config    = config_resp.json()
        roster_data       = backend_config.get("roster", [])
        backend_active_zone = backend_config.get("active_zone", "Area A (Hazardous)")
    else:
        roster_data = []
        backend_active_zone = "Area A (Hazardous)"
except Exception:
    roster_data = []
    backend_active_zone = "Area A (Hazardous)"

# --- SIDEBAR ---
st.sidebar.title("⚙️ Control Panel")
st.sidebar.markdown("---")

run_checkbox = st.sidebar.checkbox("🟢 Start Monitoring", value=False)
st.session_state.run = run_checkbox

if st.sidebar.button("📥 Export Logs to CSV"):
    if st.session_state.logs:
        df = pd.DataFrame(st.session_state.logs)
        df.to_csv("compliance_logs.csv", index=False)
        st.sidebar.success("✅ Logs exported!")
    else:
        st.sidebar.warning("No logs to export yet.")

st.sidebar.markdown("---")
st.sidebar.title("👷 Shift Management")
current_shift = st.sidebar.selectbox(
    "⏱️ Active Shift",
    ["Morning (08:00 - 16:00)", "Evening (16:00 - 00:00)", "Night (00:00 - 08:00)"],
)

def update_zone_on_backend():
    new_zone = st.session_state.get("zone_selector")
    if new_zone:
        try:
            requests.post(f"{backend_url}/config/zone", json={"zone": new_zone}, timeout=2)
        except Exception:
            pass

zone_options = ["Area A (Hazardous)", "Area B (Loading)", "Area C (Assembly)"]
try:
    default_zone_idx = zone_options.index(backend_active_zone)
except ValueError:
    default_zone_idx = 0

active_zone = st.sidebar.selectbox(
    "📍 Camera Location",
    zone_options,
    index=default_zone_idx,
    key="zone_selector",
    on_change=update_zone_on_backend,
)

st.sidebar.markdown("**📝 Worker Roster**")
if roster_data:
    st.sidebar.dataframe(pd.DataFrame(roster_data), hide_index=True, use_container_width=True)
else:
    st.sidebar.warning("Backend disconnected. Roster unavailable.")

st.sidebar.markdown("---")
st.sidebar.info("Powered by **Streamlit**, **FastAPI**, and **YOLOv8**.")

# --- MAIN LAYOUT ---
st.markdown(
    "<h1 style='color:#f1f5f9; margin-bottom:0;'>🏗️ Safety Monitoring Dashboard</h1>",
    unsafe_allow_html=True,
)
st.markdown(
    "<p style='color:#22c55e; font-weight:600; font-size:1.05rem; margin-top:4px;'>"
    "🟢 LIVE SYSTEM STATUS: OPTIMAL</p>",
    unsafe_allow_html=True,
)
st.markdown("<br>", unsafe_allow_html=True)

# ── Metric Row (4 cards) ──
col1, col2, col3, col4 = st.columns(4)
m_workers    = col1.empty()
m_violations = col2.empty()
m_compliance = col3.empty()
m_falling    = col4.empty()

st.markdown("<br>", unsafe_allow_html=True)

# ── Main Feed & Alerts ──
col_main, col_side = st.columns([2.2, 1])

with col_main:
    st.markdown("### 📷 Live Camera Feed")
    video_placeholder = st.empty()

with col_side:
    st.markdown("### 🚨 Worker Status")
    alerts_placeholder = st.empty()
    st.markdown("### 📍 Zone Tracking")
    zone_placeholder = st.empty()

st.markdown("<hr style='border-color:#1e293b;'>", unsafe_allow_html=True)

# ── Bottom Section ──
col_chart, col_logs = st.columns([1, 1])
with col_chart:
    st.markdown("### 📊 Violations Trend")
    chart_placeholder = st.empty()

with col_logs:
    st.markdown("### 📝 Incident Log")
    table_placeholder = st.empty()


# ── Helper: render idle metric cards ──
def render_idle_metrics():
    for m, label in [
        (m_workers,    "Active Workers"),
        (m_violations, "Violations"),
        (m_compliance, "Compliance"),
        (m_falling,    "Fallen Workers"),
    ]:
        m.markdown(
            f'<div class="metric-card"><div class="metric-label">{label}</div>'
            f'<div class="metric-value" style="color:#475569;">–</div></div>',
            unsafe_allow_html=True,
        )


# ── Helper: build worker status card HTML ──
def worker_card_html(wd: dict) -> str:
    wid        = wd.get("worker_id", "?")
    wname      = wd.get("worker_name", f"Worker #{wid}")
    compliant  = wd.get("compliant", False)
    has_helmet = wd.get("has_helmet", False)
    has_vest   = wd.get("has_vest", False)
    is_falling = wd.get("is_falling", False)
    wrong_zone = wd.get("wrong_zone", False)
    risk_score = wd.get("risk_score", 0)
    assigned   = wd.get("assigned_zone", "")

    helmet_badge = (
        '<span class="badge badge-ok">🪖 Helmet ✔</span>'
        if has_helmet else
        '<span class="badge badge-missing">🪖 No Helmet</span>'
    )
    vest_badge = (
        '<span class="badge badge-ok">🦺 Vest ✔</span>'
        if has_vest else
        '<span class="badge badge-missing">🦺 No Vest</span>'
    )
    fall_badge = '<span class="badge badge-fall">🆘 FALLEN</span>' if is_falling else ""
    zone_badge = (
        f'<span class="badge badge-zone">📍 Wrong Zone</span>' if wrong_zone else ""
    )

    if is_falling:
        card_class  = "worker-card falling"
        status_html = '<span class="worker-status-fall">🆘 EMERGENCY — FALLEN WORKER!</span>'
    elif compliant:
        card_class  = "worker-card"
        status_html = '<span class="worker-status-ok">✅ Compliant</span>'
    else:
        card_class  = "worker-card violation"
        status_html = '<span class="worker-status-warn">⚠️ VIOLATION</span>'

    return f"""
    <div class="{card_class}">
        <div class="worker-name">{wname} &nbsp;<span style="color:#64748b;font-size:0.8rem;">#{wid}</span></div>
        <div style="margin-top:4px;">{status_html}</div>
        <div style="margin-top:6px;">{helmet_badge}{vest_badge}{fall_badge}{zone_badge}</div>
        <div class="worker-detail">Risk Score: <b style="color:#f59e0b;">{risk_score}/100</b>
        {"&nbsp;|&nbsp; Assigned: " + assigned if assigned else ""}</div>
    </div>
    """


# ═══════════════════════════════════════════════════════════
# MONITORING LOOP
# ═══════════════════════════════════════════════════════════

if st.session_state.run:
    # Embed live MJPEG stream
    video_placeholder.markdown(
        f"<img src='{backend_url}/stream' style='width:100%;border-radius:10px;"
        f"border:2px solid #1e293b;'>",
        unsafe_allow_html=True,
    )

    last_log_time = 0

    while st.session_state.run:
        try:
            response = requests.get(f"{backend_url}/status", timeout=2)
            if response.status_code == 200:
                data = response.json()

                metrics        = data.get("metrics", {})
                workers_detail = data.get("workers_detail", [])
                recent_alerts  = data.get("recent_alerts", [])
                falling_count  = data.get("falling_workers", 0)

                current_workers    = metrics.get("workers", 0)
                current_violations = metrics.get("violations", 0)
                compliance_pct     = metrics.get("compliance", 100.0)

                # ── 1. Update Metric Cards ──────────────────────────────
                m_workers.markdown(
                    f'<div class="metric-card">'
                    f'<div class="metric-label">Active Workers</div>'
                    f'<div class="metric-value">{current_workers}</div>'
                    f'<div class="metric-sub">in camera view</div></div>',
                    unsafe_allow_html=True,
                )
                m_violations.markdown(
                    f'<div class="metric-card {"danger" if current_violations > 0 else "success"}">'
                    f'<div class="metric-label">Violations</div>'
                    f'<div class="metric-value">{current_violations}</div>'
                    f'<div class="metric-sub">this frame</div></div>',
                    unsafe_allow_html=True,
                )
                m_compliance.markdown(
                    f'<div class="metric-card {"success" if compliance_pct == 100 else "danger"}">'
                    f'<div class="metric-label">Compliance</div>'
                    f'<div class="metric-value">{compliance_pct:.0f}%</div>'
                    f'<div class="metric-sub">PPE + Zone</div></div>',
                    unsafe_allow_html=True,
                )
                m_falling.markdown(
                    f'<div class="metric-card {"danger" if falling_count > 0 else "success"}">'
                    f'<div class="metric-label">Fallen Workers</div>'
                    f'<div class="metric-value">{falling_count}</div>'
                    f'<div class="metric-sub">{"🆘 EMERGENCY" if falling_count > 0 else "None detected"}</div></div>',
                    unsafe_allow_html=True,
                )

                # ── 2. Worker Status Cards (alerts panel) ───────────────
                if workers_detail:
                    cards_html = "".join(worker_card_html(wd) for wd in workers_detail)
                else:
                    cards_html = """
                    <div style="background:#1e293b;border:2px dashed #334155;padding:20px;
                                border-radius:10px;text-align:center;">
                        <p style="color:#64748b;font-weight:600;margin:0;">👁️ No workers detected in frame.</p>
                    </div>
                    """
                alerts_placeholder.markdown(cards_html, unsafe_allow_html=True)

                # ── 3. Zone Tracking Table ──────────────────────────────
                active_roster = []
                for i in range(current_workers):
                    if workers_detail and i < len(workers_detail):
                        wd = workers_detail[i]
                        name     = wd.get("worker_name", f"Worker-{i}")
                        assigned = wd.get("assigned_zone", "Unknown")
                        wz       = wd.get("wrong_zone", False)
                        status   = "❌ Wrong Zone" if wz else "✅ Correct Zone"
                    elif roster_data:
                        w        = roster_data[i % len(roster_data)]
                        name     = w.get("Name", f"Worker-{i}")
                        assigned = w.get("Zone", "Unknown")
                        status   = "❌ Wrong Zone" if assigned != active_zone else "✅ Correct Zone"
                    else:
                        name, assigned, status = f"Worker-{i}", "Unknown", "✅ Correct Zone"
                    active_roster.append({"Worker": name, "Assigned Zone": assigned, "Status": status})

                if active_roster:
                    zone_df = pd.DataFrame(active_roster)

                    def color_status(val):
                        c = "#ef4444" if "Wrong" in val else "#22c55e"
                        return f"color: {c}; font-weight: bold;"

                    zone_placeholder.dataframe(
                        zone_df.style.map(color_status, subset=["Status"]),
                        hide_index=True,
                        use_container_width=True,
                    )
                else:
                    zone_placeholder.info("No workers in view.")

                # ── 4. Log alerts to session (dedup by id) ──────────────
                current_time = time.time()
                if current_time - last_log_time >= 1.0:
                    for ah in recent_alerts:
                        if not any(
                            log.get("ID") == ah.get("id")
                            for log in st.session_state.logs
                        ):
                            try:
                                ts_val = datetime.fromisoformat(
                                    ah.get("timestamp", "")
                                ).strftime("%H:%M:%S")
                            except Exception:
                                ts_val = datetime.now().strftime("%H:%M:%S")

                            st.session_state.logs.append({
                                "ID":        ah.get("id"),
                                "Time":      ts_val,
                                "Violation": ah.get("message"),
                                "Severity":  ah.get("severity"),
                            })
                            st.session_state.total_violations += 1

                    last_log_time = current_time

                    # ── 5. Update chart + table ─────────────────────────
                    df = pd.DataFrame(st.session_state.logs)
                    if not df.empty:
                        display_df = df.drop(columns=["ID"]) if "ID" in df.columns else df
                        chart_data = df.groupby("Time").size()
                        chart_placeholder.line_chart(chart_data)
                        table_placeholder.dataframe(
                            display_df.tail(10), use_container_width=True
                        )

            else:
                st.warning(f"Backend returned status {response.status_code}")

        except RequestException as e:
            st.error(f"⏳ Waiting for backend… ({e})")
            time.sleep(2)

        time.sleep(0.5)

else:
    # ── Idle state ──
    render_idle_metrics()

    video_placeholder.markdown(
        """
        <div style="background:#1e293b;border:2px dashed #334155;padding:60px 20px;
                    border-radius:10px;text-align:center;">
            <p style="color:#64748b;font-size:1.1rem;font-weight:600;margin:0;">
                👈 Enable monitoring from the sidebar to start the live feed.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    alerts_placeholder.markdown(
        """
        <div style="background:#1e293b;border:2px dashed #334155;padding:20px;
                    border-radius:10px;text-align:center;">
            <p style="color:#64748b;font-weight:600;margin:0;">System Idle.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    zone_placeholder.markdown(
        """
        <div style="background:#1e293b;border:2px dashed #334155;padding:20px;
                    border-radius:10px;text-align:center;">
            <p style="color:#64748b;font-weight:600;margin:0;">Awaiting camera feed…</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.session_state.logs:
        df = pd.DataFrame(st.session_state.logs)
        display_df = df.drop(columns=["ID"]) if "ID" in df.columns else df
        table_placeholder.dataframe(display_df.tail(10), use_container_width=True)
        chart_placeholder.line_chart(df.groupby("Time").size())
