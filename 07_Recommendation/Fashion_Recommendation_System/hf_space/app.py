from pathlib import Path
import joblib
import numpy as np
import streamlit as st
import torch
from PIL import Image
from torchvision import models
from torchvision.transforms import Compose, Normalize, Resize, ToTensor

KLASOR = Path(__file__).parent
GORSEL = KLASOR / "women_fashion"
st.set_page_config(page_title="Moda Görsel Öneri Sistemi", layout="wide")

donustur = Compose([Resize((224, 224)), ToTensor(), Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])


def l2(a):
    return a / np.linalg.norm(a, axis=1, keepdims=True)


@st.cache_resource
def yukle():
    ag = models.vgg16(weights=None).features
    ag.load_state_dict(torch.load(KLASOR / "models" / "vgg16_features.pt", map_location="cpu"))
    ag.eval()
    return ag, joblib.load(KLASOR / "models" / "fashion_model.joblib")


def renk_histogrami(img):
    hsv = np.asarray(img.convert("RGB").resize((112, 112)).convert("HSV")).reshape(-1, 3)
    h, _ = np.histogramdd(hsv, bins=(12, 3, 3), range=((0, 256),) * 3)
    return np.sqrt(h.ravel() / h.sum())


ag, paket = yukle()
dosyalar = list(paket["dosyalar"])

st.title("Moda Görsel Öneri Sistemi")
st.write(
    "Katalogdan bir görsel seçin ya da kendi görselinizi yükleyin. VGG16 özellikleri ile renk histogramı birleştirilir, "
    "kosinüs benzerliğine göre en yakın katalog görselleri önerilir."
)

beta = st.slider("beta (renk histogramının ağırlığı, 0 yalnız VGG16)", 0.0, 2.0, float(paket["beta"]), 0.1)
adet = st.slider("Öneri sayısı", 1, 12, 3)
yuklenen = st.file_uploader("Kendi görselinizi yükleyin (isteğe bağlı)", type=["png", "jpg", "jpeg", "webp"])
secim = st.selectbox("Ya da katalogdan seçin", dosyalar, index=dosyalar.index("dark, elegant, sleeveless dress that reaches down to about mid-calf.jpg") if "dark, elegant, sleeveless dress that reaches down to about mid-calf.jpg" in dosyalar else 0)

X = l2(np.hstack([paket["cnn"], beta * paket["renk_hist"]]))

if yuklenen is not None:
    img = Image.open(yuklenen).convert("RGB")
    with torch.no_grad():
        cnn = l2(ag(donustur(img).unsqueeze(0)).mean(dim=(2, 3)).numpy())
    q = l2(np.hstack([cnn, beta * renk_histogrami(img)[None, :]]))[0]
    skor = X @ q
else:
    img = Image.open(GORSEL / secim).convert("RGB")
    no = dosyalar.index(secim)
    skor = X @ X[no]
    skor[no] = -9

sira = np.argsort(-skor, kind="stable")[:adet]
sol, sag = st.columns([1, 3])
sol.subheader("Girdi")
sol.image(img, width="stretch")
sag.subheader("Öneriler")
kolonlar = sag.columns(min(adet, 4))
for n, j in enumerate(sira):
    kol = kolonlar[n % len(kolonlar)]
    kol.image(Image.open(GORSEL / dosyalar[j]).convert("RGB"), width="stretch")
    kol.caption(f"{dosyalar[j]} (benzerlik {skor[j]:.4f})")

st.caption(
    "Uyarı: Katalog 96 görselden oluşur. Defterdeki ölçümde renk benzerliği rastgele seçime göre arttı, tür isabeti ise linkteki düzleştirilmiş özellikten biraz düşük kaldı."
)
