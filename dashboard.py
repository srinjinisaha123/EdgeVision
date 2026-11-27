import streamlit as st
import sqlite3
import pandas as pd
import time
from datetime import datetime

# 1. Page Configuration
st.set_page_config(
    page_title="EdgeVision Telematics Dashboard",
    page_icon="🛡️",
    layout="wide"
)

# Style Header
st.title("🛡️ EdgeVision: Real-Time Telematics & ADAS Analytics")
st.markdown("---")

# 2. Database Loader & Safety Score Functions
def load_data():
    try:
        conn = sqlite3.connect("edgevision_telematics.db")
        df = pd.read_sql_query("SELECT * FROM safety_logs ORDER BY id DESC", conn)
        conn.close()
        return df
    except Exception:
        return pd.DataFrame(columns=["id", "timestamp", "event_type", "details"])

def calculate_safety_score(df):
    if df.empty:
        return 100, "SAFE", "green"

    weights = {
        "DRIVER_DROWSINESS": 10,
        "FORWARD_COLLISION_HAZARD": 8,
        "DRIVER_YAWN": 5,
        "DRIVER_DISTRACTION": 6,
    }

    penalty = sum(weights.get(event, 5) for event in df["event_type"])
    score = max(0, 100 - penalty)

    if score >= 80:
        return score, "SAFE", "green"
    elif score >= 50:
        return score, "CAUTION", "orange"
    else:
        return score, "HIGH RISK", "red"

# 3. Fetch Latest Data
df = load_data()

# 4. Sidebar Controls
st.sidebar.header("🕹️ Dashboard Controls")
auto_refresh = st.sidebar.checkbox("Enable Live Auto-Refresh (2s)", value=True)

event_options = ["ALL"] + sorted(df["event_type"].unique().tolist()) if not df.empty else ["ALL"]
selected_event = st.sidebar.selectbox("Filter Event Log", event_options)

if st.sidebar.button("🗑️ Clear Telematics Log"):
    try:
        conn = sqlite3.connect("edgevision_telematics.db")
        c = conn.cursor()
        c.execute("DELETE FROM safety_logs")
        conn.commit()
        conn.close()
        st.sidebar.success("Database cleared successfully!")
        df = load_data()
    except Exception:
        pass

# 5. Driver Safety Score & Export Row (Phase 1 Upgrade)
score, risk_status, risk_color = calculate_safety_score(df)

score_col, status_col, export_col = st.columns([2, 2, 1.5])
with score_col:
    st.metric(label="🏆 Driver Safety Score", value=f"{score} / 100")
    st.progress(int(score))

with status_col:
    st.markdown("**Current Risk Level**")
    st.markdown(f"### :{risk_color}[● {risk_status}]")

with export_col:
    st.markdown("**Trip Report**")
    csv_data = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇️ Export CSV",
        data=csv_data,
        file_name=f"edgevision_telematics_{datetime.now().strftime('%Y%m%d')}.csv",
        mime="text/csv",
        disabled=df.empty,
    )

st.markdown("---")

# 6. Top Level KPI Metrics (Your Existing Section)
col1, col2, col3 = st.columns(3)
total_alerts = len(df)
drowsy_count = len(df[df["event_type"] == "DRIVER_DROWSINESS"]) if not df.empty else 0
collision_count = len(df[df["event_type"] == "FORWARD_COLLISION_HAZARD"]) if not df.empty else 0

with col1:
    st.metric(label="🚨 Total Safety Violations", value=total_alerts)
with col2:
    st.metric(
        label="😴 Driver Fatigue Events",
        value=drowsy_count,
        delta="High Priority" if drowsy_count > 3 else "Normal",
        delta_color="inverse"
    )
with col3:
    st.metric(
        label="🚗 Forward Collision Warnings",
        value=collision_count,
        delta="Critical" if collision_count > 5 else "Normal",
        delta_color="inverse"
    )

st.markdown("---")

# 7. Analytics & Logs Section (Your Existing Section + Warning Fix)
col_left, col_right = st.columns([1, 2])

with col_left:
    st.subheader("📊 Violations by Type")
    if not df.empty:
        type_counts = df["event_type"].value_counts()
        st.bar_chart(type_counts, color="#FF4B4B")
    else:
        st.info("No safety violations recorded yet. Drive safely!")

with col_right:
    st.subheader("📋 Live Telematics Event Log")
    filtered_df = df if selected_event == "ALL" else df[df["event_type"] == selected_event]
    if not filtered_df.empty:
        st.dataframe(
            filtered_df[["timestamp", "event_type", "details"]],
            width="stretch",
            hide_index=True
        )
    else:
        st.write("Awaiting live data from EdgeVision engine...")

# 8. Auto-refresh logic for real-time edge monitoring
if auto_refresh:
    time.sleep(2)
    st.rerun()