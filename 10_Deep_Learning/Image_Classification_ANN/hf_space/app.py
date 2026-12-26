import sys
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image
sys.path.insert(0, str(Path(__file__).parent))
import ann_lib as a

KLASOR = Path(__file__).parent
st.set_page_config(page_title="Fashion MNIST Sınıflandırma", layout="wide")
torch.set_num_threads(1)
SINIFLAR = a.SINIFLAR


@st.cache_resource
def modeller():
    ml, _ = a.yukle(KLASOR / "models" / "fashion_ann_link.pt", "link")
    mb, _ = a.yukle(KLASOR / "models" / "fashion_ann_benim.pt", "benim")
    return ml, mb


@st.cache_data
def ornekler():
    d = np.load(KLASOR / "models" / "ornek_test.npz")
    return d["x"], d["y"]


@st.cache_data
def tablo(ad):
    return pd.read_csv(KLASOR / "models" / ad)


ml, mb = modeller()
x, y = ornekler()

st.title("Fashion MNIST ile Giysi Sınıflandırma")
st.write(
    "Fashion MNIST, 28x28 gri tonlu giysi görsellerinden oluşur ve on sınıfı vardır. Linkteki 784, 300, 100, 10 nöronlu "
    "yapay sinir ağını ve benim kurduğum ağı (batch normalization ve dropout içerir) aynı veriyle eğittim. "
    "Aşağıdan bir örnek test görseli seçebilir ya da kendi görselinizi yükleyebilirsiniz."
)

t1, t2, t3 = st.tabs(["Tahmin", "Sonuç tabloları", "Karışıklık matrisi"])

with t1:
    kaynak = st.radio("Görsel kaynağı", ["Örnek test görseli", "Kendi görselim (28x28'e küçülür)"], horizontal=True)
    gercek = None
    if kaynak.startswith("Örnek"):
        sira = st.slider("Örnek sırası", 0, len(x) - 1, 0)
        r = x[sira].astype("float32") / 255.0
        gercek = SINIFLAR[int(y[sira])]
    else:
        yuk = st.file_uploader("Koyu zemin üstüne açık renkli giysi görseli", type=["png", "jpg", "jpeg"])
        if yuk is None:
            st.info("Bir görsel yükleyin ya da örnek görsel seçin.")
            st.stop()
        r = np.asarray(Image.open(yuk).convert("L").resize((28, 28))).astype("float32") / 255.0
    k1, k2 = st.columns([1, 3])
    k1.image(r, width=180, clamp=True)
    if gercek:
        k1.write("Gerçek sınıf: " + gercek)
    xt = torch.from_numpy(r[None])
    pl = a.tahmin(ml, xt)[0].numpy()
    pb = a.tahmin(mb, xt)[0].numpy()
    df = pd.DataFrame({"Link ağı": pl, "Benim ağım": pb}, index=SINIFLAR)
    k2.bar_chart(df)
    k2.write("Link ağının tahmini: " + SINIFLAR[int(pl.argmax())] + ". Benim ağımın tahmini: " + SINIFLAR[int(pb.argmax())] + ".")

with t2:
    st.subheader("Tohumlara göre sonuçlar")
    st.dataframe(tablo("ann_tohumlar.csv"), hide_index=True)
    st.subheader("Sınıf bazında rapor (benim ağım)")
    st.dataframe(tablo("ann_sinif_raporu.csv"), hide_index=True)
    st.subheader("En çok karışan sınıf çiftleri")
    st.dataframe(tablo("ann_en_cok_karisan.csv"), hide_index=True)
    st.subheader("Eğitim geçmişi")
    g = tablo("ann_gecmis.csv").set_index("epoch")
    st.line_chart(g)

with t3:
    k = np.load(KLASOR / "models" / "ann_karisiklik.npy")
    st.write("Satırlar gerçek sınıf, sütunlar tahmin edilen sınıftır (benim ağım, test kümesi).")
    st.dataframe(pd.DataFrame(k, index=SINIFLAR, columns=SINIFLAR))
