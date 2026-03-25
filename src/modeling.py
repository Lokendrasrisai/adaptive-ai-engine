import pandas as pd

TOPICS = ["AI", "BCI", "MLOps", "GeoAI", "Robotics", "Health", "Vision", "NLP"]
LEVELS = ["Beginner", "Intermediate", "Advanced"]
FORMATS = ["Article", "Course", "Paper", "Video"]

def build_user_profiles(users, items, interactions):
    merged = interactions.merge(items, on="item_id", how="left").merge(users, on="user_id", how="left")

    topic_pref = (
        merged.groupby(["user_id", "topic"])["engagement_score"]
        .mean()
        .unstack(fill_value=0)
        .reindex(columns=TOPICS, fill_value=0)
    )

    format_pref = (
        merged.groupby(["user_id", "format"])["engagement_score"]
        .mean()
        .unstack(fill_value=0)
        .reindex(columns=FORMATS, fill_value=0)
    )

    difficulty_pref = (
        merged.groupby(["user_id", "difficulty"])["engagement_score"]
        .mean()
        .unstack(fill_value=0)
        .reindex(columns=LEVELS, fill_value=0)
    )

    summary = merged.groupby("user_id").agg(
        avg_engagement=("engagement_score", "mean"),
        click_rate=("clicked", "mean"),
        completion_rate=("completed", "mean"),
        save_rate=("saved", "mean"),
        interaction_count=("item_id", "count")
    )

    profiles = pd.concat(
        [summary, topic_pref.add_prefix("topic_"), format_pref.add_prefix("format_"), difficulty_pref.add_prefix("level_")],
        axis=1
    ).reset_index()
    return profiles

def score_user_item(user_profile_row, item_row):
    score = 0.0
    score += float(user_profile_row.get(f"topic_{item_row['topic']}", 0)) * 0.45
    score += float(user_profile_row.get(f"format_{item_row['format']}", 0)) * 0.15
    score += float(user_profile_row.get(f"level_{item_row['difficulty']}", 0)) * 0.18
    score += float(user_profile_row.get("avg_engagement", 0)) * 0.12
    score += float(item_row["quality_score"]) * 0.10
    return float(score)

def generate_recommendations(users, items, interactions, profiles, top_k=8):
    seen = interactions.groupby("user_id")["item_id"].apply(set).to_dict()
    recs = []

    for _, profile in profiles.iterrows():
        uid = profile["user_id"]
        consumed = seen.get(uid, set())
        candidate_items = items[~items["item_id"].isin(consumed)].copy()
        candidate_items["relevance_score"] = candidate_items.apply(lambda row: score_user_item(profile, row), axis=1)
        candidate_items = candidate_items.sort_values("relevance_score", ascending=False).head(top_k)

        for rank, (_, row) in enumerate(candidate_items.iterrows(), start=1):
            recs.append({
                "user_id": uid,
                "rank": rank,
                "item_id": row["item_id"],
                "title": row["title"],
                "topic": row["topic"],
                "difficulty": row["difficulty"],
                "format": row["format"],
                "quality_score": row["quality_score"],
                "relevance_score": round(float(row["relevance_score"]), 4)
            })

    return pd.DataFrame(recs)

def detect_behavior_shift(users, items, interactions):
    merged = interactions.merge(items, on="item_id", how="left").merge(users, on="user_id", how="left")
    out = []

    for uid, g in merged.groupby("user_id"):
        early = g[g["phase"] == "early"]
        late = g[g["phase"] == "late"]

        early_topic = early.groupby("topic")["engagement_score"].mean().sort_values(ascending=False)
        late_topic = late.groupby("topic")["engagement_score"].mean().sort_values(ascending=False)

        early_top = early_topic.index[0] if len(early_topic) else None
        late_top = late_topic.index[0] if len(late_topic) else None
        magnitude = 0.0

        if early_top is not None and late_top is not None:
            early_score = float(early_topic.iloc[0])
            late_score = float(late_topic.iloc[0])
            magnitude = abs(late_score - early_score)

        out.append({
            "user_id": uid,
            "early_top_topic": early_top,
            "late_top_topic": late_top,
            "shift_detected": int(early_top != late_top),
            "shift_magnitude": round(float(magnitude), 4)
        })

    return pd.DataFrame(out)
