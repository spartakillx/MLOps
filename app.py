"""Entry point: `streamlit run app.py`."""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent))  # so `src` imports work on Streamlit Cloud and in Docker

st.set_page_config(page_title="NBA Game Predictor", page_icon="🏀", layout="wide")
nav = st.navigation([
    st.Page("views/predict.py", title="Predictions", icon="🏀", default=True),
    st.Page("views/monitoring.py", title="Model Monitoring", icon="📈"),
    st.Page("views/how_it_works.py", title="How It Works", icon="ℹ️"),
])
nav.run()
