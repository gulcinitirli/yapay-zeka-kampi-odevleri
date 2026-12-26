from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import altair as alt
import streamlit as st
import gymnasium as gym

KLASOR = Path(__file__).parent
st.set_page_config(page_title="CartPole DQN Ajanı", layout="wide")


def goster(kap, grafik):
    try:
        kap.altair_chart(grafik, width="stretch")
    except TypeError:
        kap.altair_chart(grafik, use_container_width=True)


@st.cache_data
def yukle():
    return joblib.load(KLASOR / "models" / "dqn_cartpole.joblib")


def ileri(w, x):
    h = np.maximum(x @ w["W1"] + w["b1"], 0.0)
    h = np.maximum(h @ w["W2"] + w["b2"], 0.0)
    return h @ w["W3"] + w["b3"]


def oyna(w, tohum, rastgele=False, max_adim=500):
    env = gym.make("CartPole-v1")
    s, _ = env.reset(seed=int(tohum))
    rng = np.random.default_rng(int(tohum))
    durumlar, bitti = [np.array(s, dtype=float)], False
    while not bitti and len(durumlar) <= max_adim:
        a = int(rng.integers(0, 2)) if rastgele else int(np.argmax(ileri(w, np.asarray(s, dtype=np.float32))))
        s, r, term, trunc, _ = env.step(a)
        durumlar.append(np.array(s, dtype=float))
        bitti = term or trunc
    env.close()
    return np.array(durumlar)


p = yukle()
st.title("CartPole oyununu öğrenen DQN ajanı")
st.write(
    "Bir arabanın üstündeki çubuğu dik tutmaya çalışan ajan. Gerçek CartPole v1 fiziği çalışır, ajanın kararlarını "
    "kaydedilmiş sinir ağı ağırlıkları verir. Bir episod en fazla 500 adımdır ve en yüksek puan 500'dür."
)

t = p["tablo"]
s1, s2, s3, s4 = st.columns(4)
s1.metric("Rastgele oyuncu ortalaması", round(float(p["rastgele"].mean()), 1))
s2.metric("Linkin DQN testi (100 episod)", round(float(p["test_link"].mean()), 1))
s3.metric("Benim DQN testi (100 episod)", round(float(p["test_benim"].mean()), 1))
s4.metric("Seçilen tohum", int(p["secilen_tohum"]))

sek1, sek2, sek3 = st.tabs(["Ajanı oynat", "Öğrenme eğrileri", "Sonuç tablosu"])

with sek1:
    c1, c2 = st.columns(2)
    tohum = c1.slider("Başlangıç durumu (tohum)", 0, 99, 7)
    secim = c2.radio("Oyuncu", ["Benim DQN", "Linkin DQN", "Rastgele"], horizontal=True)
    if secim == "Benim DQN":
        d = oyna(p["benim_w"], tohum)
    elif secim == "Linkin DQN":
        d = oyna(p["link_w"], tohum)
    else:
        d = oyna(p["benim_w"], tohum, rastgele=True)
    n = len(d) - 1
    son_konum, son_aci = float(d[-1, 0]), float(np.degrees(d[-1, 2]))
    if n >= 500:
        neden = "500 adım tamamlandı, tavan puan"
    elif abs(son_konum) > 2.4:
        neden = "araba pistin kenarına çıktı"
    else:
        neden = "çubuk 12 dereceden fazla yattı"
    m1, m2, m3 = st.columns(3)
    m1.metric("Puan (adım sayısı)", n)
    m2.metric("Oyun nasıl bitti", neden)
    m3.metric("Son konum / son açı", str(round(son_konum, 2)) + " / " + str(round(son_aci, 1)))
    adim = st.slider("Gösterilecek adım", 1, max(n, 1), max(n, 1))
    df = pd.DataFrame({"Adım": np.arange(adim + 1), "Konum": d[: adim + 1, 0], "Açı (derece)": np.degrees(d[: adim + 1, 2])})
    g1 = alt.Chart(df).mark_line().encode(x="Adım", y=alt.Y("Konum", scale=alt.Scale(domain=[-2.6, 2.6]))).properties(title="Araba konumu (sınır 2,4)", height=280)
    g2 = alt.Chart(df).mark_line(color="tomato").encode(x="Adım", y=alt.Y("Açı (derece)", scale=alt.Scale(domain=[-14, 14]))).properties(title="Çubuk açısı (sınır 12 derece)", height=280)
    k1, k2 = st.columns(2)
    goster(k1, g1)
    goster(k2, g2)

with sek2:
    rows = []
    for ad, anahtar in (("Link DQN", "egri_link"), ("Benim DQN", "egri_benim")):
        for ts, sk in p[anahtar].items():
            h = pd.Series(sk).rolling(20, min_periods=1).mean()
            rows.append(pd.DataFrame({"Episod": np.arange(1, len(sk) + 1), "Puan": h.values, "Sürüm": ad, "Tohum": "Tohum " + str(ts), "Çizgi": ad + " " + str(ts)}))
    egri = pd.concat(rows, ignore_index=True)
    g = alt.Chart(egri).mark_line().encode(x="Episod", y="Puan", color="Sürüm", detail="Çizgi").properties(title="Eğitim puanı (20 episodluk hareketli ortalama)", height=360)
    goster(st, g)
    dr = []
    for ts, a in p["dogrulama"].items():
        dr.append(pd.DataFrame({"Episod": a[:, 0], "Doğrulama puanı": a[:, 1], "Tohum": "Tohum " + str(ts)}))
    dr = pd.concat(dr, ignore_index=True)
    g = alt.Chart(dr).mark_line(point=True).encode(x="Episod", y="Doğrulama puanı", color="Tohum").properties(title="Benim DQN doğrulama puanı", height=300)
    goster(st, g)
    st.caption("Doğrulama puanı bir tohumda 500'e çıkıp sonra düşebiliyor. Bu yüzden eğitim sonu ağırlığı yerine doğrulamaya göre en iyi ağırlık kaydedildi.")

with sek3:
    st.dataframe(t, width="stretch")
    st.caption("Test ortalamaları eğitimde ve doğrulamada kullanılmayan 100 başlangıç durumunda açgözlü oynatılarak alındı.")
