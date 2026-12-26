from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

KLASOR = Path(__file__).parent
st.set_page_config(page_title="Yemek Teslimat Süresi Tahmini", layout="centered")


@st.cache_resource
def model_yukle(dosya):
    return joblib.load(KLASOR / "models" / dosya)


st.title("Yemek Teslimat Süresi Tahmini")
st.write("Zafer Acar'ın Yapay Zeka Kampı ödevi. Modelin nasıl kurulduğu Food_Delivery_Time_Prediction.ipynb defterinde adım adım anlatılıyor.")

st.subheader("Yemek teslimat süresi tahmini")
st.write("Veri: Hindistan'da 45.584 yemek siparişi. Model Random Forest, 13 bilgiyi kullanıyor. "
         "Test R2 değeri yaklaşık 0,82, ortalama hata yaklaşık 3,1 dakika.")
paket = model_yukle("food_delivery_model.joblib")
s1, s2 = st.columns(2)
yas = s1.slider("Kurye yaşı", 18, 50, 29)
puan = s2.slider("Kurye puanı", 2.5, 5.0, 4.7, step=0.1)
mesafe_km = s1.slider("Restoran ile adres arası mesafe (km)", 1.0, 21.0, 6.0, step=0.5)
saat = s2.slider("Siparişin verildiği saat", 0, 23, 20)
trafik = s1.selectbox("Trafik", ["Low", "Medium", "High", "Jam"], index=2,
                      format_func=lambda x: {"Low": "Az", "Medium": "Orta", "High": "Yoğun", "Jam": "Sıkışık"}[x])
hava = s2.selectbox("Hava", ["Sunny", "Cloudy", "Fog", "Windy", "Stormy", "Sandstorms"], index=1,
                    format_func=lambda x: {"Sunny": "Güneşli", "Cloudy": "Bulutlu", "Fog": "Sisli", "Windy": "Rüzgarlı",
                                           "Stormy": "Fırtınalı", "Sandstorms": "Kum fırtınalı"}[x])
coklu = s1.selectbox("Kuryenin aynı anda taşıdığı diğer sipariş sayısı", [0, 1, 2, 3], index=1)
arac_durumu = s2.selectbox("Araç durumu (0 en kötü, 3 en iyi)", [0, 1, 2, 3], index=1)
arac_turu = s1.selectbox("Araç türü", ["motorcycle", "scooter", "electric_scooter", "bicycle"],
                         format_func=lambda x: {"motorcycle": "Motosiklet", "scooter": "Skuter",
                                                "electric_scooter": "Elektrikli skuter", "bicycle": "Bisiklet"}[x])
siparis_turu = s2.selectbox("Sipariş türü", ["Meal", "Snack", "Drinks", "Buffet"],
                            format_func=lambda x: {"Meal": "Yemek", "Snack": "Atıştırmalık", "Drinks": "İçecek", "Buffet": "Büfe"}[x])
sehir = s1.selectbox("Şehir türü", ["Metropolitian", "Urban", "Semi-Urban"],
                     format_func=lambda x: {"Metropolitian": "Büyükşehir", "Urban": "Kentsel", "Semi-Urban": "Yarı kentsel"}[x])
festival = s2.selectbox("Festival günü mü", ["No", "Yes"], format_func=lambda x: {"No": "Hayır", "Yes": "Evet"}[x])
hazirlik = st.select_slider("Restoranın hazırlık süresi (dakika)", options=[5, 10, 15], value=10)
girdi = pd.DataFrame({"yas": [yas], "puan": [puan], "mesafe_km": [mesafe_km], "arac_durumu": [arac_durumu],
                      "coklu_teslimat": [coklu], "siparis_saati": [saat], "hazirlik_dk": [hazirlik],
                      "hava": [hava], "trafik": [trafik], "siparis_turu": [siparis_turu],
                      "arac_turu": [arac_turu], "festival": [festival], "sehir": [sehir]})
tahmin = float(paket["model"].predict(girdi[paket["ozellikler"]])[0])
st.metric("Tahmini teslimat süresi (dakika)", f"{tahmin:.1f}")
