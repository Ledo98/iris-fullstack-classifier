"""
Iris Classifier — Streamlit UI.

Collects the 4 flower measurements, sends them to the API's POST /predict
endpoint and shows the predicted species.

API contract (matches the course repo, see api/README.md):
    POST /predict   body: {"feature_array": [sepal_len, sepal_w, petal_len, petal_w]}
    response:       {"prediction": {"class_id ": int, "class_name": str},
                     "logged_to_db": bool}

The API address comes from the API_URL environment variable so that the same
file works everywhere:
    - inside Docker Compose:  http://api:8000   (service name, set in compose.yaml)
    - local run without Compose: export API_URL=http://localhost:8000
"""

import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://api:8000")

SPECIES_META = {
    "setosa": {"name": "Setosa", "emoji": "🌸"},
    "versicolor": {"name": "Versicolor", "emoji": "🌺"},
    "virginica": {"name": "Virginica", "emoji": "🌻"},
}
PRESETS = {
    "Custom (type your own values)": (5.1, 3.5, 1.4, 0.2),
    "Setosa-like example": (5.1, 3.5, 1.4, 0.2),
    "Versicolor-like example": (6.0, 2.9, 4.5, 1.5),
    "Virginica-like example": (6.5, 3.0, 5.5, 2.0),
}

st.set_page_config(page_title="Iris Classifier", page_icon="🌸", layout="centered")

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("ℹ️ About")
    st.markdown(
        "This app is the **client** of a small distributed system: it sends the "
        "measurements over HTTP to a **FastAPI** server, which uses a trained "
        "scikit-learn model and stores every prediction in **PostgreSQL**."
    )
    st.markdown(f"**API address:** `{API_URL}`")
    st.markdown(f"Interactive API docs: {API_URL}/docs")

# ---------------------------------------------------------------- header
st.title("🌸 Iris Flower Classifier")
st.markdown(
    "Enter the four flower measurements in centimetres and press **Predict** — "
    "the model will tell you which iris species it is."
)

# ---------------------------------------------------------------- inputs
# initialize the fields with sensible defaults on first load
_DEFAULTS = PRESETS["Setosa-like example"]
for _key, _value in zip(
    ["sepal_length", "sepal_width", "petal_length", "petal_width"], _DEFAULTS
):
    if _key not in st.session_state:
        st.session_state[_key] = _value

preset = st.selectbox("Quick examples", list(PRESETS.keys()))
default_values = PRESETS[preset]

if preset != "Custom (type your own values)":
    st.session_state["sepal_length"] = default_values[0]
    st.session_state["sepal_width"] = default_values[1]
    st.session_state["petal_length"] = default_values[2]
    st.session_state["petal_width"] = default_values[3]

col1, col2 = st.columns(2)

sepal_length = col1.number_input(
    "Sepal length (cm)", min_value=0.1, max_value=10.0, step=0.1, format="%.1f", key="sepal_length"
)
sepal_width = col2.number_input(
    "Sepal width (cm)", min_value=0.1, max_value=10.0, step=0.1, format="%.1f", key="sepal_width"
)
petal_length = col1.number_input(
    "Petal length (cm)", min_value=0.1, max_value=10.0, step=0.1, format="%.1f", key="petal_length"
)
petal_width = col2.number_input(
    "Petal width (cm)", min_value=0.1, max_value=10.0, step=0.1, format="%.1f", key="petal_width"
)

# ---------------------------------------------------------------- predict
if st.button("🔮 Predict", type="primary", use_container_width=True):
    # The API expects exactly one key: feature_array (order matters:
    # sepal length, sepal width, petal length, petal width)
    payload = {"feature_array": [sepal_length, sepal_width, petal_length, petal_width]}
    with st.spinner("Sending the measurements to the API…"):
        try:
            response = requests.post(f"{API_URL}/predict", json=payload, timeout=10)
            response.raise_for_status()
            data = response.json()
        except requests.exceptions.ConnectionError:
            st.error(
                f"Cannot reach the API at `{API_URL}`. "
                "Make sure the API service is running (in Compose it must be called by its "
                "service name, e.g. http://api:8000)."
            )
            st.stop()
        except requests.exceptions.RequestException as exc:
            st.error(f"API request failed: {exc}")
            st.stop()

    result = data["prediction"]
    species = result.get("class_name", "unknown")
    meta = SPECIES_META.get(species, {"name": species.capitalize(), "emoji": "🌼"})

    st.success(f"### {meta['emoji']} Predicted species: {meta['name']}")

    m1, m2 = st.columns(2)
    m1.metric("Species", meta["name"])
    m2.metric(
        "Saved to PostgreSQL",
        "Yes ✅" if data.get("logged_to_db") else "No ⚠️",
        help="Every prediction is logged by the API into the 'inferences' table.",
    )

    with st.expander("Raw API response"):
        st.json(data)

st.divider()
st.caption(
    "Iris Full-Stack Classifier — Streamlit UI + FastAPI + PostgreSQL, "
    "orchestrated with Docker Compose."
)