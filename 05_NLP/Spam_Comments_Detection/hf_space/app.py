from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

KLASOR = Path(__file__).parent
st.set_page_config(page_title='Spam Yorum Tespiti', layout="centered")

ORNEKLER = {'Reklam yorumu': 'Subscribe to my channel for free gift cards, check out my video https://bit.ly/abc', 'Sıradan şarkı yorumu': 'I love this song so much, it brings back memories', 'Çağrı içeren yorum': 'Win $500 now! Click the link and follow my page please', 'Normal yorum': 'who is still listening to this in 2025?', 'Bağlantılı yorum': 'Check this out: https://thecleverprogrammer.com/'}
KUCUK_HARF = False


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


st.title('Spam Yorum Tespiti')
st.write("Zafer Acar'ın Yapay Zeka Kampı ödevi. Modelin nasıl kurulduğu Spam_Comments_Detection.ipynb defterinde adım adım anlatılıyor.")
st.write('YouTube yorumlarının spam olup olmadığını tahmin eder. Veri: beş videonun 1956 yorumu (tekrarlar atılınca 1742). Model TF IDF + LinearSVC. Hiç görmediği test kümesinde (349 yorum) doğruluk 0,9628, bir videoyu tamamen dışarıda bırakan sınamada 0,9273 çıktı. Model reklam dilini ve bağlantıları öğrenmiştir, kısa ve alışılmadık yorumlarda yanılabilir.')

paket = model_yukle("spam_comment_model.joblib")
model = paket["model"]
adlar = paket["siniflar"]

secim = st.selectbox("Örnek seçin ya da kendi metninizi yazın", ["Kendi metnimi yazacağım"] + list(ORNEKLER))
baslangic = "" if secim == "Kendi metnimi yazacağım" else ORNEKLER[secim]
metin = st.text_area('Yorum metni', value=baslangic, height=120, key="metin_" + secim)

if metin.strip() == "":
    st.info("Tahmin için bir metin yazın ya da bir örnek seçin.")
else:
    girdi = metin.lower() if KUCUK_HARF else metin
    puan, olcu = skorlar(model, girdi)
    sira = int(np.argmax(puan))
    st.metric("Tahmin", adlar[sira])
    st.bar_chart(pd.Series(puan, index=adlar, name=olcu))
    st.caption("Kullanılan model: " + str(paket["model_adi"]) + ". " + 'Bu bir karar değil tahmindir. LinearSVC olasılık vermediği için çubuk grafik karar puanından hesaplanan göreli güvendir, kalibre edilmiş olasılık değildir.')
