import sys
from pathlib import Path
import pandas as pd
import streamlit as st
import torch
sys.path.insert(0, str(Path(__file__).parent))
import nwp_lib as n

KLASOR = Path(__file__).parent
st.set_page_config(page_title="Sonraki Kelime Tahmini", layout="wide")
torch.set_num_threads(1)


@st.cache_resource
def modeller():
    ml, dl, tl = n.yukle(KLASOR / "models" / "nwp_link.pt", "link")
    mb, db, tb = n.yukle(KLASOR / "models" / "nwp_benim.pt", "benim")
    return (ml, dl, tl), (mb, db, tb)


@st.cache_data
def tablo(ad):
    return pd.read_csv(KLASOR / "models" / ad)


(ml, dl, tl), (mb, db, tb) = modeller()

st.title("Sonraki Kelime Tahmini")
st.write(
    "Sherlock Holmes maceralarının İngilizce metniyle eğittiğim iki LSTM modeli var. Birincisi linkteki mimariyi "
    "(Embedding 100, LSTM 150) izliyor, ikincisi benim kurduğum modeldir. Metin kutusuna İngilizce bir başlangıç "
    "yazın, iki model de sıradaki kelimeyi tahmin etsin. Modeller İngilizce metinden öğrendiği için Türkçe "
    "başlangıçlarda anlamlı öneri vermez."
)

t1, t2, t3 = st.tabs(["Tahmin", "Sonuçlar", "Eğitim geçmişi"])

with t1:
    ornekler = ["I will leave if they", "Holmes took up his", "It was a very", "Watson and I walked into the"]
    sec = st.selectbox("Hazır başlangıç", ornekler)
    metin = st.text_input("Ya da kendi başlangıcınızı yazın", value=sec)
    k = st.slider("Gösterilecek öneri sayısı", 3, 10, 5)
    adet = st.slider("Üretilecek kelime sayısı", 1, 8, 3)
    if len(metin.strip()) == 0:
        st.warning("Lütfen bir başlangıç yazın.")
    else:
        a, b = st.columns(2)
        for kap, ad, m, d, t in [(a, "Link modeli", ml, dl, tl), (b, "Benim modelim", mb, db, tb)]:
            kap.subheader(ad)
            oneri = n.sonraki_kelimeler(m, metin, d["sozluk"], t, d["uzunluk"], k)
            df = pd.DataFrame(oneri, columns=["Kelime", "Olasılık"])
            df["Olasılık"] = df["Olasılık"].round(3)
            kap.dataframe(df, hide_index=True)
            kap.write("Üretilen devam: " + n.uret(m, metin, d["sozluk"], t, d["uzunluk"], adet))

with t2:
    st.subheader("Doğruluk karşılaştırması")
    st.dataframe(tablo("nwp_sonuc.csv"), hide_index=True)
    st.subheader("Örnek başlangıçlar")
    st.dataframe(tablo("nwp_ornekler.csv"), hide_index=True)

with t3:
    for ad, baslik in [("nwp_gecmis_link.csv", "Link modeli"), ("nwp_gecmis_benim.csv", "Benim modelim")]:
        g = tablo(ad)
        st.subheader(baslik)
        sut = [c for c in g.columns if c != "epoch"]
        st.line_chart(g.set_index("epoch")[sut] if "epoch" in g.columns else g[sut])
