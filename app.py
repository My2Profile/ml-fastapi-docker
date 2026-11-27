"""Streamlit front end: the user moves sliders, the page calls POST /predict on the FastAPI service."""
import os

import pandas as pd
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")  # in Docker Compose this becomes http://api:8000

st.set_page_config(page_title="Iris classifier", page_icon="🌸")
st.title("Iris species classifier")
st.caption(f"Front end for the FastAPI model service at {API_URL}")

left, right = st.columns(2)
with left:
    sepal_length = st.slider("Sepal length (cm)", 4.0, 8.0, 5.8, 0.1)
    sepal_width = st.slider("Sepal width (cm)", 2.0, 4.5, 3.0, 0.1)
with right:
    petal_length = st.slider("Petal length (cm)", 1.0, 7.0, 4.3, 0.1)
    petal_width = st.slider("Petal width (cm)", 0.1, 2.5, 1.3, 0.1)

if st.button("Predict", type="primary"):
    payload = {
        "sepal_length": sepal_length,
        "sepal_width": sepal_width,
        "petal_length": petal_length,
        "petal_width": petal_width,
    }
    try:
        response = requests.post(f"{API_URL}/predict", json=payload, timeout=5)
        response.raise_for_status()
        result = response.json()
        st.success(f"Predicted species: **{result['prediction']}**")
        st.metric("Model confidence", f"{result['probability']:.0%}")

        st.subheader("All species, ranked")
        ranked = pd.DataFrame(result["all_probabilities"]).set_index("species")
        st.bar_chart(ranked["probability"], horizontal=True)
        st.dataframe(ranked.style.format({"probability": "{:.1%}"}))
        st.caption(f"Served by model: {result.get('model_version', 'unknown')}")
    except requests.exceptions.ConnectionError:
        st.error(f"Cannot reach the API at {API_URL}. Is it running? (uvicorn main:app)")
    except requests.exceptions.HTTPError as err:
        st.error(f"The API returned an error: {err}")
