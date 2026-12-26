from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

KLASOR = Path(__file__).parent
st.set_page_config(page_title="Hibrit Moda Öneri Sistemi", layout="wide")


@st.cache_resource
def model_yukle():
    return joblib.load(KLASOR / "models" / "hybrid_model.joblib")


paket = model_yukle()
urun, S, P, R = paket["urun"], paket["S"], paket["P"], paket["R"]

st.title("Hibrit Moda Öneri Sistemi")
st.write(
    "Bir kullanıcı ve baktığı bir ürün seçin. Sistem, içerik benzerliği (ürün adı, marka, kategori, renk ve beden metninden "
    "TF IDF ile hesaplanır) ile kullanıcının benzer ürünlere verdiği puan tahminini alpha ağırlığıyla birleştirir. "
    "Kullanıcının zaten puanladığı ürünler ve baktığı ürün listeden çıkarılır."
)

sol, orta, sag = st.columns(3)
kullanici = sol.number_input("Kullanıcı numarası (1 ile 100)", 1, 100, 6)
urun_no = orta.number_input("Baktığı ürün numarası (1 ile 1000)", 1, 1000, 11)
adet = sag.slider("Öneri sayısı", 1, 20, 10)
alpha = st.slider("alpha (1 yalnız içerik, 0 yalnız puan tahmini)", 0.0, 1.0, float(paket["alpha"]), 0.05)

k, i = int(kullanici) - 1, int(urun_no) - 1
st.subheader("Baktığı ürün")
st.dataframe(urun.iloc[[i]], hide_index=True, width="stretch")

skor = alpha * S[i] + (1 - alpha) * (P[k] - 1) / 4
skor = skor.astype("float64")
skor[R[k]] = -1
skor[i] = -1
sira = np.lexsort((np.arange(len(skor)), -skor))[:adet]

tablo = urun.iloc[sira].copy()
tablo.insert(0, "Ürün no", sira + 1)
tablo["İçerik benzerliği"] = S[i][sira].round(3)
tablo["Tahmin puanı"] = P[k][sira].round(2)
tablo["Hibrit skor"] = skor[sira].round(3)
st.subheader("Önerilen ürünler")
st.dataframe(tablo, hide_index=True, width="stretch")

st.caption(
    "Uyarı: Veri sentetik görünüyor ve her ürüne tek puan verilmiş. Defterde SVD genel ortalamayı geçemedi (RMSE 1,227 ile 1,208), "
    "bu yüzden puan tahmini zayıf bir sinyaldir. Ayrıntılar defterdedir."
)
