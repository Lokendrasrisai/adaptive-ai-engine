# Adaptive AI Engine

A portfolio-grade personalized intelligence system that:
- simulates multiple users and content items
- learns user preference profiles from behavior history
- generates personalized recommendations
- detects preference shifts over time
- visualizes personalization quality in a polished Streamlit dashboard

## Run locally

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python -m src.pipeline
streamlit run app/streamlit_app.py
```

## Outputs
- `outputs/users.csv`
- `outputs/items.csv`
- `outputs/interactions.csv`
- `outputs/recommendations.csv`
- `outputs/behavior_shift_summary.json`
- `outputs/model_metrics.txt`
