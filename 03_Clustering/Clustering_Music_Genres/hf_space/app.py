from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

KLASOR = Path(__file__).parent
st.set_page_config(page_title="Müzik Kümeleme", layout="centered")


@st.cache_resource
def model_yukle(dosya):
    return joblib.load(KLASOR / "models" / dosya)


st.title("Şarkı Kümeleme (Clustering Music Genres)")
st.write("Zafer Acar'ın Yapay Zeka Kampı ödevi. Modelin nasıl kurulduğu Clustering_Music_Genres.ipynb defterinde adım adım anlatılıyor.")
st.write("Veri: Spotify'ın 1994 şarkısı. Model bir şarkıyı ses özelliklerine göre 6 kümeden birine atar ve ses olarak en yakın 5 şarkıyı gösterir. Kümeler türden bağımsız, yaklaşık ruh hali ve enerji gruplarıdır.")

paket = model_yukle("music_genres_clustering_model.joblib")
orta = paket["girdi_ozeti"]["median"]

sol, sag = st.columns(2)
bilgi = {}
bilgi["Beats Per Minute (BPM)"] = sol.number_input("Dakikadaki vuruş (BPM)", min_value=37, max_value=206, value=int(orta["Beats Per Minute (BPM)"]), step=1)
bilgi["Energy"] = sag.number_input("Enerji (Energy)", min_value=3, max_value=100, value=int(orta["Energy"]), step=1)
bilgi["Danceability"] = sol.number_input("Dans edilebilirlik (Danceability)", min_value=10, max_value=96, value=int(orta["Danceability"]), step=1)
bilgi["Loudness (dB)"] = sag.number_input("Ses şiddeti, dB (Loudness)", min_value=-27, max_value=-2, value=int(orta["Loudness (dB)"]), step=1)
bilgi["Liveness"] = sol.number_input("Canlılık (Liveness)", min_value=2, max_value=99, value=int(orta["Liveness"]), step=1)
bilgi["Valence"] = sag.number_input("Neşe (Valence)", min_value=3, max_value=99, value=int(orta["Valence"]), step=1)
bilgi["Length (Duration)"] = sol.number_input("Süre, saniye (Length)", min_value=93, max_value=1412, value=int(orta["Length (Duration)"]), step=5)
bilgi["Acousticness"] = sag.number_input("Akustiklik (Acousticness)", min_value=0, max_value=99, value=int(orta["Acousticness"]), step=1)
bilgi["Speechiness"] = sol.number_input("Konuşma oranı (Speechiness)", min_value=2, max_value=55, value=int(orta["Speechiness"]), step=1)

girdi = pd.DataFrame([bilgi])[paket["ozellikler"]]
kume = int(paket["model"].predict(girdi)[0])
st.metric("Şarkının kümesi", f"{kume}: {paket['kume_adlari'][kume]}")

olcekli = paket["model"].named_steps["hazirlik"].transform(girdi)
uzaklik = np.sqrt(((paket["sarki_matrisi"] - olcekli) ** 2).sum(axis=1))
en_yakin = paket["sarkilar"].iloc[np.argsort(uzaklik)[:5]].copy()
en_yakin["Küme adı"] = en_yakin["Kume"].map(paket["kume_adlari"])
st.subheader("Ses olarak en yakın 5 şarkı")
st.dataframe(en_yakin[["Title", "Artist", "Top Genre", "Year", "Küme adı"]].reset_index(drop=True))

st.subheader("Kümenin ortalama ses profili")
st.dataframe(paket["kume_profili"].loc[[kume]].T)
st.caption(f"Kullanılan model: {paket['model_adi']}. Girdi ortancası verinin ortancasıdır. Mesafe, modelin kullandığı ölçekli 9 ses özelliği üzerinden hesaplanır.")
