import streamlit as st
import pandas as pd

# Deine Screener-Logik importieren
from screener_full import run_screener  # <- Name der Datei anpassen, falls anders

# ==============================
# Streamlit App
# ==============================
st.set_page_config(
    page_title="Aktien-Screener",
    layout="wide",
)

st.title("📈 Aktien-Screener – Fair Value, 1Y-Potenzial & ATH-Distanz")

st.markdown(
    """
    Diese App berechnet:
    - aktuelles Fair-Value-Potenzial (`pot_now_%`)
    - 1-Jahres-Potenzial (`pot_1y_%`)
    - Abstand zum All-Time-High (`dist_to_ath_%`)
    """
)

# Damit der Screener nicht bei jedem kleinen UI-Update alles neu lädt
@st.cache_data(show_spinner=True)
def load_data() -> pd.DataFrame:
    return run_screener()

df = load_data()

# Kleine Filter oben (optional)
col1, col2 = st.columns(2)
with col1:
    min_pot = st.slider("Min. 1Y-Potenzial [%]", -100.0, 300.0, 0.0, 5.0)
with col2:
    max_ath_dist = st.slider("Max. Abstand zum ATH [%]", 0.0, 90.0, 90.0, 5.0)

mask = (df["pot_1y_%"] >= min_pot) & (df["dist_to_ath_%"] <= max_ath_dist)
df_filtered = df[mask].reset_index(drop=True)

st.subheader("Ergebnis-Tabelle")
st.dataframe(df_filtered, use_container_width=True)

# Optional: CSV-Download
csv = df_filtered.to_csv(index=False).encode("utf-8")
st.download_button(
    label="📥 Gefilterte Liste als CSV herunterladen",
    data=csv,
    file_name="screener_result.csv",
    mime="text/csv",
)
