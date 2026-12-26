from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

KLASOR = Path(__file__).parent
st.set_page_config(page_title="Garson Bahşişi Tahmini", layout="centered")


@st.cache_resource
def model_yukle(dosya):
    return joblib.load(KLASOR / "models" / dosya)


st.title("Garson Bahşişi Tahmini")
st.write("Zafer Acar'ın Yapay Zeka Kampı ödevi. Modelin nasıl kurulduğu Waiter_Tips_Prediction.ipynb defterinde adım adım anlatılıyor.")

st.subheader("Garson bahşişi tahmini")
st.write("Veri: bir restoranda 244 hesap. Model yalnızca hesap tutarına bakıyor. Test R2 değeri yaklaşık 0,55.")
paket = model_yukle("waiter_tips_model.joblib")
hesap = st.number_input("Hesap tutarı (dolar)", min_value=3.0, max_value=60.0, value=25.0, step=0.5)
girdi = pd.DataFrame({"total_bill": [hesap]})
tahmin = float(paket["model"].predict(girdi[paket["ozellikler"]])[0])
st.metric("Tahmini bahşiş (dolar)", f"{max(tahmin, 0):.2f}")
st.caption(f"Bu, hesabın yaklaşık yüzde {max(tahmin, 0) / hesap * 100:.1f} kadarı.")
