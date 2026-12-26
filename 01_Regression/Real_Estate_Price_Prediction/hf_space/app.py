from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

KLASOR = Path(__file__).parent
st.set_page_config(page_title="Konut Fiyatı Tahmini", layout="centered")


@st.cache_resource
def model_yukle(dosya):
    return joblib.load(KLASOR / "models" / dosya)


st.title("Konut Fiyatı Tahmini")
st.write("Zafer Acar'ın Yapay Zeka Kampı ödevi. Modelin nasıl kurulduğu Real_Estate_Price_Prediction.ipynb defterinde adım adım anlatılıyor.")

st.subheader("Konut birim alan fiyatı tahmini")
st.write("Veri: Tayvan'da 414 konut satışı. Model yalnızca iki bilgiyi kullanıyor: en yakın MRT istasyonuna mesafe "
         "ve yürüme mesafesindeki market sayısı. Test R2 değeri yaklaşık 0,55.")
paket = model_yukle("real_estate_model.joblib")
mesafe = st.slider("En yakın MRT istasyonuna mesafe (metre)", 20, 6500, 500, step=10)
market = st.slider("Yakındaki market sayısı", 0, 10, 6)
girdi = pd.DataFrame({"mrt_mesafe": [float(mesafe)], "market_sayisi": [market]})
tahmin = float(paket["model"].predict(girdi[paket["ozellikler"]])[0])
st.metric("Tahmini birim alan fiyatı (veri setinin birimiyle)", f"{max(tahmin, 0):.1f}")
if tahmin < 0:
    st.warning("Doğrusal model bu uç değerlerde eksi sonuç verdi, fiyat 0 olarak gösterildi. "
               "Veride böyle konutlar çok az olduğu için bu bölgede tahmine güvenilmez.")
