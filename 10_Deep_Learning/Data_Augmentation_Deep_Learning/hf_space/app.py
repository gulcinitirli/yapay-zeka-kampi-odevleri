import sys
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image
sys.path.insert(0, str(Path(__file__).parent))
import aug_lib as a

KLASOR = Path(__file__).parent
st.set_page_config(page_title="Veri Artırma", layout="wide")
torch.set_num_threads(1)


@st.cache_resource
def modeller():
    ad = {"Artırmasız": "augsuz", "Link artırması": "link", "Benim artırmam": "benim"}
    return {k: a.yukle(KLASOR / "models" / ("mnist_kucuk_" + v + ".pt"))[0] for k, v in ad.items()}


@st.cache_data
def rakamlar():
    d = np.load(KLASOR / "models" / "ornek_rakam.npz")
    return d["x"], d["y"]


@st.cache_data
def tablo(ad, indeks=None):
    return pd.read_csv(KLASOR / "models" / ad, index_col=indeks)


st.title("Veri Artırma (Data Augmentation)")
st.write(
    "Bu uygulamada iki şeye bakabilirsiniz. Birincisi bir fotoğrafa uygulanan temel dönüşümler (çevirme, gri ton, "
    "doygunluk, parlaklık, döndürme, kırpma). İkincisi, MNIST rakamlarında artırmanın küçük bir ağın başarısına "
    "etkisi. Rakam modelleri 1024 nöronlu üç ağdır: artırmasız, linkteki artırmayla ve benim artırmamla eğitilmiş."
)

t1, t2, t3, t4 = st.tabs(["Fotoğraf dönüşümleri", "Rakam artırma", "Rakam sınıflama", "Sonuçlar"])

with t1:
    yuk = st.file_uploader("Kendi fotoğrafınız (isteğe bağlı)", type=["png", "jpg", "jpeg"])
    if yuk is not None:
        im = Image.open(yuk).convert("RGB")
        im.thumbnail((500, 500))
        foto = np.asarray(im).astype("float64") / 255.0
    else:
        foto = a.kedi_oku(KLASOR / "chelsea_cat.png")
    c1, c2, c3 = st.columns(3)
    kat = c1.slider("Doygunluk katsayısı", 0.0, 5.0, 3.0, 0.5)
    delta = c2.slider("Parlaklık ekleme", -0.6, 0.6, 0.4, 0.1)
    oran = c3.slider("Merkez kırpma oranı", 0.2, 1.0, 0.5, 0.1)
    liste = [
        ("Orijinal", foto), ("Yatay çevirme", a.yatay_cevir(foto)), ("Gri ton", a.gri(foto)),
        ("Doygunluk", a.doygunluk(foto, kat)), ("Parlaklık", a.parlaklik(foto, delta)),
        ("90 derece döndürme", a.dondur90(foto, 1)), ("Merkez kırpma", a.merkez_kirp(foto, oran)),
        ("Gri ton, çevrilmiş", a.yatay_cevir(a.gri(foto))),
    ]
    sat1 = st.columns(4)
    sat2 = st.columns(4)
    kaplar = sat1 + sat2
    for kap, (ad, r) in zip(kaplar, liste):
        kap.image(np.clip(np.ascontiguousarray(r), 0, 1), caption=ad)

x, y = rakamlar()

with t2:
    st.write("Aynı rakama linkteki ve benim artırmamın uygulanmış hâli. Tohumu değiştirerek farklı rastgele sonuçlar görebilirsiniz.")
    tohum = st.number_input("Tohum", 0, 999, 0)
    bas = st.slider("İlk rakam sırası", 0, len(x) - 8, 0)
    xb = torch.from_numpy(x[bas:bas + 8].astype("float32") / 255.0)
    g = torch.Generator().manual_seed(int(tohum))
    li = a.link_artir(xb, g).clamp(0, 1).numpy()
    be = a.benim_artir(xb, g).numpy()
    for ad, r in [("Orijinal", xb.numpy()), ("Link artırması", li), ("Benim artırmam", be)]:
        st.write(ad)
        kol = st.columns(8)
        for j in range(8):
            kol[j].image(np.clip(r[j], 0, 1), width=80)

with t3:
    kaynak = st.radio("Rakam kaynağı", ["Örnek test rakamı", "Kendi görselim (28x28'e küçülür)"], horizontal=True)
    if kaynak.startswith("Örnek"):
        sira = st.slider("Örnek sırası", 0, len(x) - 1, 0)
        r = x[sira].astype("float32") / 255.0
        st.write("Gerçek etiket: " + str(int(y[sira])))
    else:
        yuk2 = st.file_uploader("Siyah zemin üstüne beyaz rakam", type=["png", "jpg", "jpeg"], key="rakam")
        if yuk2 is None:
            st.info("Bir görsel yükleyin ya da örnek rakam seçin.")
            st.stop()
        r = np.asarray(Image.open(yuk2).convert("L").resize((28, 28))).astype("float32") / 255.0
    st.image(r, width=140, clamp=True)
    xt = torch.from_numpy(r[None])
    sonuc = {}
    for ad, m in modeller().items():
        with torch.no_grad():
            sonuc[ad] = torch.softmax(m(xt), 1)[0].numpy()
    df = pd.DataFrame(sonuc, index=[str(i) for i in range(10)])
    st.bar_chart(df)
    st.write("Tahminler: " + ", ".join(k + " için " + str(int(v.argmax())) for k, v in sonuc.items()))

with t4:
    st.subheader("Beş tohumun özeti (1024 nöronlu ağlar)")
    st.dataframe(tablo("aug_ozet.csv"))
    st.subheader("Tohum bazında sonuçlar")
    st.dataframe(tablo("aug_tohumlar.csv"), hide_index=True)
    st.subheader("4096 nöronlu büyük ağlar (tohum 0, 50 epoch)")
    st.dataframe(tablo("aug_buyuk_sonuc.csv"), hide_index=True)
