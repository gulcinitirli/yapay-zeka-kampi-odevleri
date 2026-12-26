from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

KLASOR = Path(__file__).parent
st.set_page_config(page_title="Kullanıcı Segmentasyonu", layout="centered")


@st.cache_resource
def model_yukle(dosya):
    return joblib.load(KLASOR / "models" / dosya)


st.title("Kullanıcı Profili Çıkarma ve Segmentasyon")
st.write("Zafer Acar'ın Yapay Zeka Kampı ödevi. Modelin nasıl kurulduğu User_Profiling_Segmentation.ipynb defterinde adım adım anlatılıyor.")
st.write("Veri: bir reklam kampanyasındaki 1000 sosyal medya kullanıcısı. Model kullanıcıyı 7 davranış sütununa bakarak 4 segmentten birine atar.")
st.warning("Dürüstlük notu: sütunları karıştırınca da aynı küme kalitesi çıktığı için bu veride doğal bir küme yapısı yok. Segmentler pazarlama için yaklaşık gruplardır, kesin sınıf değildir. Yaş, gelir ve cinsiyet segmentlerle ilişkisizdir.")

paket = model_yukle("user_profiling_model.joblib")
orta = paket["girdi_ozeti"]["median"]

sol, sag = st.columns(2)
bilgi = {}
bilgi["Time Spent Online (hrs/weekday)"] = sol.number_input("Hafta içi günlük süre, saat", min_value=0.5, max_value=5.0, value=float(orta["Time Spent Online (hrs/weekday)"]), step=0.1)
bilgi["Time Spent Online (hrs/weekend)"] = sag.number_input("Hafta sonu günlük süre, saat", min_value=1.0, max_value=8.0, value=float(orta["Time Spent Online (hrs/weekend)"]), step=0.1)
bilgi["Likes and Reactions"] = sol.number_input("Beğeni ve tepki sayısı", min_value=100, max_value=10000, value=int(orta["Likes and Reactions"]), step=100)
bilgi["Followed Accounts"] = sag.number_input("Takip edilen hesap sayısı", min_value=10, max_value=500, value=int(orta["Followed Accounts"]), step=5)
bilgi["Click-Through Rates (CTR)"] = sol.number_input("Tıklama oranı (CTR)", min_value=0.0, max_value=0.25, value=float(orta["Click-Through Rates (CTR)"]), step=0.01)
bilgi["Conversion Rates"] = sag.number_input("Dönüşüm oranı", min_value=0.0, max_value=0.10, value=float(orta["Conversion Rates"]), step=0.01)
bilgi["Ad Interaction Time (sec)"] = sol.number_input("Reklamla etkileşim süresi, saniye", min_value=5, max_value=180, value=int(orta["Ad Interaction Time (sec)"]), step=5)

girdi = pd.DataFrame([bilgi])[paket["ozellikler"]]
segment = int(paket["model"].predict(girdi)[0])
profil = paket["kume_profili"]

st.metric("Kullanıcının segmenti", f"{segment}: {paket['kume_adlari'][segment]}")
st.write(f"Bu segmentte {int(profil.loc[segment, 'kullanici_sayisi'])} kullanıcı var (yüzde {profil.loc[segment, 'yuzde']}).")

st.subheader("Segmentin ortalama davranışı")
davranis = pd.DataFrame({
    "Girdiğiniz değer": girdi.iloc[0],
    "Segment ortalaması": profil.loc[segment, paket["ozellikler"]],
})
st.dataframe(davranis)

st.subheader("Segmentin demografik görünümü")
st.write(f"En sık yaş grubu {profil.loc[segment, 'en_sik_yas']}, en sık gelir grubu {profil.loc[segment, 'en_sik_gelir']}, erkek payı yüzde {profil.loc[segment, 'erkek_payi_yuzde']}.")
st.bar_chart(profil["kullanici_sayisi"].rename(index=paket["kume_adlari"]))
st.caption(f"Kullanılan model: {paket['model_adi']}. Girdi ortancası verinin ortancasıdır. Demografi kümelemeye girmedi, yalnızca segmentleri tanımlamak için kullanıldı.")
