import numpy as np
import pandas as pd

from src.config import RANDOM_STATE, N_USERS, N_ITEMS

rng = np.random.default_rng(RANDOM_STATE)

TOPICS = ["AI", "BCI", "MLOps", "GeoAI", "Robotics", "Health", "Vision", "NLP"]
LEVELS = ["Beginner", "Intermediate", "Advanced"]
FORMATS = ["Article", "Course", "Paper", "Video"]

def generate_users():
    users = []
    for i in range(1, N_USERS + 1):
        primary = rng.choice(TOPICS)
        secondary = rng.choice([t for t in TOPICS if t != primary])
        level = rng.choice(LEVELS, p=[0.25, 0.45, 0.30])
        users.append({
            "user_id": f"U{i:03d}",
            "primary_interest": primary,
            "secondary_interest": secondary,
            "skill_level": level,
            "avg_session_minutes": int(rng.integers(8, 55)),
        })
    return pd.DataFrame(users)

def generate_items():
    items = []
    for i in range(1, N_ITEMS + 1):
        topic = rng.choice(TOPICS)
        difficulty = rng.choice(LEVELS, p=[0.3, 0.4, 0.3])
        fmt = rng.choice(FORMATS)
        quality = np.round(rng.uniform(0.55, 0.98), 3)
        items.append({
            "item_id": f"I{i:03d}",
            "title": f"{topic} {fmt} {i}",
            "topic": topic,
            "difficulty": difficulty,
            "format": fmt,
            "quality_score": quality,
        })
    return pd.DataFrame(items)

def _difficulty_affinity(user_level, item_level):
    order = {"Beginner": 0, "Intermediate": 1, "Advanced": 2}
    diff = abs(order[user_level] - order[item_level])
    return {0: 1.0, 1: 0.72, 2: 0.45}[diff]

def generate_interactions(users, items):
    rows = []
    for _, u in users.iterrows():
        n = int(rng.integers(18, 36))
        sampled = items.sample(n=n, replace=False, random_state=int(rng.integers(0, 1_000_000)))

        for idx, (_, item) in enumerate(sampled.iterrows()):
            topic_affinity = 1.0 if item["topic"] == u["primary_interest"] else 0.72 if item["topic"] == u["secondary_interest"] else 0.34
            diff_affinity = _difficulty_affinity(u["skill_level"], item["difficulty"])
            format_bonus = 0.08 if item["format"] in ["Course", "Video"] and u["avg_session_minutes"] > 25 else 0.0

            base_score = 0.45 * topic_affinity + 0.25 * diff_affinity + 0.20 * float(item["quality_score"]) + format_bonus
            engagement = float(np.clip(base_score + rng.normal(0, 0.09), 0.05, 0.99))

            phase = "early" if idx < n // 2 else "late"
            if u["user_id"] in {"U004", "U009", "U017", "U021", "U028"} and phase == "late":
                shift_topic = "MLOps"
                if item["topic"] == shift_topic:
                    engagement = float(np.clip(engagement + 0.20, 0.05, 0.99))
                elif item["topic"] == u["primary_interest"]:
                    engagement = float(np.clip(engagement - 0.10, 0.05, 0.99))

            rows.append({
                "user_id": u["user_id"],
                "item_id": item["item_id"],
                "engagement_score": round(engagement, 3),
                "clicked": int(engagement > 0.45),
                "completed": int(engagement > 0.63),
                "saved": int(engagement > 0.72),
                "phase": phase
            })
    return pd.DataFrame(rows)
