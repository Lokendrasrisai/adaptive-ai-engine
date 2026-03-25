import json
import joblib

from src.config import (
    OUTPUTS_DIR, MODELS_DIR, USERS_PATH, ITEMS_PATH, INTERACTIONS_PATH,
    RECOMMENDATIONS_PATH, SHIFT_PATH, METRICS_PATH, MODEL_PATH, TOP_K
)
from src.utils import ensure_dirs
from src.data_generation import generate_users, generate_items, generate_interactions
from src.modeling import build_user_profiles, generate_recommendations, detect_behavior_shift

def main():
    ensure_dirs([OUTPUTS_DIR, MODELS_DIR])

    print("Step 1/5: Generating users and items...")
    users = generate_users()
    items = generate_items()

    print("Step 2/5: Generating interaction history...")
    interactions = generate_interactions(users, items)

    print("Step 3/5: Building adaptive user profiles...")
    profiles = build_user_profiles(users, items, interactions)

    print("Step 4/5: Generating personalized recommendations...")
    recs = generate_recommendations(users, items, interactions, profiles, top_k=TOP_K)

    print("Step 5/5: Detecting behavior shifts...")
    shifts = detect_behavior_shift(users, items, interactions)

    users.to_csv(USERS_PATH, index=False)
    items.to_csv(ITEMS_PATH, index=False)
    interactions.to_csv(INTERACTIONS_PATH, index=False)
    recs.to_csv(RECOMMENDATIONS_PATH, index=False)

    shift_summary = {
        "users_with_shift": int(shifts["shift_detected"].sum()),
        "total_users": int(len(shifts)),
        "avg_shift_magnitude": round(float(shifts["shift_magnitude"].mean()), 4),
        "shifted_users": shifts[shifts["shift_detected"] == 1].sort_values("shift_magnitude", ascending=False).to_dict(orient="records")
    }
    with open(SHIFT_PATH, "w", encoding="utf-8") as f:
        json.dump(shift_summary, f, indent=2)

    metrics = []
    metrics.append(f"Users: {len(users)}")
    metrics.append(f"Items: {len(items)}")
    metrics.append(f"Interactions: {len(interactions)}")
    metrics.append(f"Average recommendations per user: {round(len(recs)/len(users), 2)}")
    metrics.append(f"Users with detected preference shift: {shift_summary['users_with_shift']}/{shift_summary['total_users']}")
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(metrics))

    joblib.dump({"profiles": profiles, "config_top_k": TOP_K}, MODEL_PATH)

    print(f"Saved users to: {USERS_PATH}")
    print(f"Saved items to: {ITEMS_PATH}")
    print(f"Saved interactions to: {INTERACTIONS_PATH}")
    print(f"Saved recommendations to: {RECOMMENDATIONS_PATH}")
    print(f"Saved shift summary to: {SHIFT_PATH}")
    print(f"Saved model artifacts to: {MODEL_PATH}")
    print("\n".join(metrics))

if __name__ == "__main__":
    main()
