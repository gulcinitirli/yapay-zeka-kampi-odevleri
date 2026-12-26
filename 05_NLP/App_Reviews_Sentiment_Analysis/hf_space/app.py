from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

KLASOR = Path(__file__).parent
st.set_page_config(page_title='Uygulama Yorumu Duygu Analizi', layout="centered")

ORNEKLER = {'Beğeni': 'Great app, fast and simple, I love it', 'Şikayet': 'It keeps crashing after the last update, terrible', 'Olumsuzluk içeren': "Not good, i can't login anymore", 'Kararsız': 'It is ok but needs dark mode', 'Sert eleştiri': 'Worst app, I want my money back'}
KUCUK_HARF = True


@st.cache_resource
def model_yukle(dosya):
    return joblib.load(KLASOR / "models" / dosya)


def skorlar(model, metin):
    son = model.steps[-1][1]
    if hasattr(son, "predict_proba"):
        return model.predict_proba([metin])[0], "Olasılık"
    d = np.atleast_1d(model.decision_function([metin])[0]).astype(float)
    if d.size == 1:
        d = np.array([-d[0], d[0]])
    e = np.exp(d - d.max())
    return e / e.sum(), "Göreli güven"


st.title('Uygulama Yorumu Duygu Analizi')
st.write("Zafer Acar'ın Yapay Zeka Kampı ödevi. Modelin nasıl kurulduğu App_Reviews_Sentiment_Analysis.ipynb defterinde adım adım anlatılıyor.")
st.write("Uygulama yorumunun duygusunu Negatif, Nötr ya da Pozitif olarak tahmin eder. Veri: Telegram'ın 22.816 Google Play yorumu (tekrarlar atılınca 16.519). Etiket yıldızdan geliyor (1 ile 2 Negatif, 3 Nötr, 4 ile 5 Pozitif). Testte doğruluk 0,7594 ve macro F1 0,5399. Pozitif ve Negatif yorumlarda makul, Nötr yorumlarda zayıftır.")

paket = model_yukle("app_review_model.joblib")
model = paket["model"]
adlar = paket["siniflar"]

secim = st.selectbox("Örnek seçin ya da kendi metninizi yazın", ["Kendi metnimi yazacağım"] + list(ORNEKLER))
baslangic = "" if secim == "Kendi metnimi yazacağım" else ORNEKLER[secim]
metin = st.text_area('Yorum metni (İngilizce)', value=baslangic, height=120, key="metin_" + secim)

if metin.strip() == "":
    st.info("Tahmin için bir metin yazın ya da bir örnek seçin.")
else:
    girdi = metin.lower() if KUCUK_HARF else metin
    puan, olcu = skorlar(model, girdi)
    sira = int(np.argmax(puan))
    st.metric("Tahmin", adlar[sira])
    st.bar_chart(pd.Series(puan, index=adlar, name=olcu))
    st.caption("Kullanılan model: " + str(paket["model_adi"]) + ". " + 'Etiketler yıldızdan geldiği için bazı yorumlarda etiket ile metin uyuşmaz (örneğin 5 yıldız verip sadece ok yazan yorumlar).')
