from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

KLASOR = Path(__file__).parent
st.set_page_config(page_title='Ukrayna Rusya Tweet Duygu Analizi', layout="centered")

ORNEKLER = {'Olumsuz haber': 'This is a horrible tragedy, innocent people are suffering', 'Barış umudu': 'I hope for peace and a quick end to this war', 'Tarafsız haber': 'The meeting about the grain deal will take place on Tuesday', 'Destek': 'We stand with Ukraine and support the brave people', 'Olumsuzluk içeren': 'This is not good at all'}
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


st.title('Ukrayna Rusya Tweet Duygu Analizi')
st.write("Zafer Acar'ın Yapay Zeka Kampı ödevi. Modelin nasıl kurulduğu Ukraine_Russia_Twitter_Sentiment.ipynb defterinde adım adım anlatılıyor.")
st.write("İngilizce tweetin duygusunu Negatif, Nötr ya da Pozitif olarak tahmin eder. Dikkat: etiketler insan emeği değil VADER sözlüğünden geliyor, bu yüzden model VADER'ı taklit ediyor. Testte doğruluk 0,6946 ve macro F1 0,646 (hep Negatif demek 0,5064). Olumsuzlukları ve ironiyi iyi anlamaz, ciddi bir duygu ölçümü için kullanılmamalıdır.")

paket = model_yukle("tweet_sentiment_model.joblib")
model = paket["model"]
adlar = paket["siniflar"]

secim = st.selectbox("Örnek seçin ya da kendi metninizi yazın", ["Kendi metnimi yazacağım"] + list(ORNEKLER))
baslangic = "" if secim == "Kendi metnimi yazacağım" else ORNEKLER[secim]
metin = st.text_area('Tweet metni (İngilizce)', value=baslangic, height=120, key="metin_" + secim)

if metin.strip() == "":
    st.info("Tahmin için bir metin yazın ya da bir örnek seçin.")
else:
    girdi = metin.lower() if KUCUK_HARF else metin
    puan, olcu = skorlar(model, girdi)
    sira = int(np.argmax(puan))
    st.metric("Tahmin", adlar[sira])
    st.bar_chart(pd.Series(puan, index=adlar, name=olcu))
    st.caption("Kullanılan model: " + str(paket["model_adi"]) + ". " + 'LinearSVC olasılık vermediği için çubuk grafik karar puanından hesaplanan göreli güvendir, kalibre edilmiş olasılık değildir.')
