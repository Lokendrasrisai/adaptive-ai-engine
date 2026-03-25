import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

import json
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from src.config import USERS_PATH, ITEMS_PATH, INTERACTIONS_PATH, RECOMMENDATIONS_PATH, SHIFT_PATH, METRICS_PATH

st.set_page_config(page_title="Adaptive AI Engine", layout="wide")

st.markdown("""
<style>
.block-container {padding-top: 2rem; padding-bottom: 2rem;}
div[data-testid="stMetricValue"] {font-size: 2rem;}
html, body, [class*="css"] {font-family: Inter, Arial, sans-serif;}
</style>
""", unsafe_allow_html=True)

st.title("Adaptive AI Engine")
st.subheader("Personalized Intelligence System for Dynamic User Modeling and Recommendation")

if not USERS_PATH.exists():
    st.warning("Run `python -m src.pipeline` first.")
    st.stop()

users = pd.read_csv(USERS_PATH)
items = pd.read_csv(ITEMS_PATH)
interactions = pd.read_csv(INTERACTIONS_PATH)
recs = pd.read_csv(RECOMMENDATIONS_PATH)
shift_summary = json.loads(SHIFT_PATH.read_text(encoding="utf-8"))

c1, c2, c3, c4 = st.columns(4)
c1.metric("Users", len(users))
c2.metric("Items", len(items))
c3.metric("Interactions", len(interactions))
c4.metric("Users With Shift", shift_summary["users_with_shift"])

left, right = st.columns([1.2, 0.8])

with right:
    st.markdown("### System Signal")
    st.info(
        "This engine models user preferences from behavior history, scores unseen content, "
        "and adapts when user interests shift over time."
    )
    st.markdown("### Shift Summary")
    st.write(f"**Average shift magnitude:** {shift_summary['avg_shift_magnitude']}")
    shifted_preview = pd.DataFrame(shift_summary["shifted_users"]).head(6)
    if not shifted_preview.empty:
        st.dataframe(shifted_preview, use_container_width=True, hide_index=True)

with left:
    st.markdown("### Personalized Recommendations")
    user_id = st.selectbox("Select user", users["user_id"].tolist())
    user_meta = users[users["user_id"] == user_id].iloc[0]

    box1, box2, box3 = st.columns(3)
    box1.metric("Primary Interest", user_meta["primary_interest"])
    box2.metric("Secondary Interest", user_meta["secondary_interest"])
    box3.metric("Skill Level", user_meta["skill_level"])

    user_recs = recs[recs["user_id"] == user_id].sort_values("rank")
    st.dataframe(
        user_recs[["rank", "title", "topic", "difficulty", "format", "relevance_score"]],
        use_container_width=True,
        hide_index=True
    )

st.markdown("### Personalization Analytics")
a1, a2 = st.columns(2)

with a1:
    topic_counts = recs.groupby("topic").size().sort_values(ascending=False)
    fig = plt.figure(figsize=(8, 4.5))
    plt.bar(topic_counts.index, topic_counts.values)
    plt.xticks(rotation=45, ha="right")
    plt.ylabel("Recommendation Count")
    plt.title("Recommended Content by Topic")
    st.pyplot(fig)

with a2:
    fmt_counts = recs.groupby("format").size().sort_values(ascending=False)
    fig2 = plt.figure(figsize=(8, 4.5))
    plt.bar(fmt_counts.index, fmt_counts.values)
    plt.ylabel("Recommendation Count")
    plt.title("Recommended Content by Format")
    st.pyplot(fig2)

st.markdown("### Behavior History Snapshot")
hist = interactions.merge(items[["item_id", "topic", "format"]], on="item_id", how="left")
hist_user = hist[hist["user_id"] == user_id].copy()
st.dataframe(
    hist_user[["item_id", "topic", "format", "engagement_score", "clicked", "completed", "saved", "phase"]].head(20),
    use_container_width=True,
    hide_index=True
)

if METRICS_PATH.exists():
    st.markdown("### Run Metrics")
    st.code(METRICS_PATH.read_text(encoding="utf-8"))
