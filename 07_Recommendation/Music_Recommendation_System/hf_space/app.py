from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

KLASOR = Path(__file__).parent
st.set_page_config(page_title="Müzik Öneri Sistemi", layout="wide")


@st.cache_resource
def model_yukle():
    return joblib.load(KLASOR / "models" / "music_model.joblib")


paket = model_yukle()
s, Zn, oz = paket["sarkilar"], paket["Zn"], list(paket["ozellikler"])
ort, std = np.asarray(paket["ortalama"], dtype="float64"), np.asarray(paket["std"], dtype="float64")

st.title("Müzik Öneri Sistemi")
st.write(
    "Spotify 2000 şarkı verisinde dokuz ses özelliğinin (dans edilebilirlik, enerji, ses şiddeti, konuşma, akustiklik, canlılık, "
    "pozitiflik, tempo, süre) kosinüs benzerliği ile popülerliği alpha ağırlığıyla birleştirir. Spotify API anahtarı gerekmez."
)

alpha = st.slider("alpha (1 yalnız benzerlik, 0 yalnız popülerlik)", 0.0, 1.0, float(paket["alpha"]), 0.05)
adet = st.slider("Öneri sayısı", 1, 20, 5)
mod = st.radio("Girdi", ["Listeden şarkı seç", "Kendi özelliklerimi gireyim"], horizontal=True)

if mod == "Listeden şarkı seç":
    etiket = (s["Title"] + " | " + s["Artist"]).tolist()
    varsayilan = etiket.index("Believer | Imagine Dragons") if "Believer | Imagine Dragons" in etiket else 0
    secim = st.selectbox("Şarkı", etiket, index=varsayilan)
    i = etiket.index(secim)
    q = Zn[i].astype("float64")
    st.dataframe(s.iloc[[i]][["Title", "Artist", "Genre", "Year", "Popularity"]], hide_index=True, width="stretch")
else:
    ilk = s[oz].mean().to_numpy()
    sol, sag = st.columns(2)
    deger = []
    for n, ad in enumerate(oz):
        kol = sol if n % 2 == 0 else sag
        deger.append(kol.number_input(ad, value=float(round(ilk[n], 1)), key=ad))
    x = (np.asarray(deger, dtype="float64") - ort) / std
    q = x / np.linalg.norm(x)
    i = None

S = (Zn.astype("float64") @ q + 1) / 2
skor = alpha * S + (1 - alpha) * s["Popularity"].to_numpy() / 100
if i is not None:
    skor[i] = -9
sira = np.lexsort((np.arange(len(skor)), -skor))[:adet]

tablo = s.iloc[sira][["Title", "Artist", "Genre", "Year", "Popularity"]].copy()
tablo["Benzerlik"] = S[sira].round(3)
tablo["Skor"] = skor[sira].round(3)
st.subheader("Önerilen şarkılar")
st.dataframe(tablo, hide_index=True, width="stretch")

st.caption(
    "Uyarı: Tür isabeti mutlak olarak düşüktür (149 tür var, alpha 0,75 ile yaklaşık yüzde 10). Alpha seçimi bir tercihtir, ayrıntılar defterdedir."
)
