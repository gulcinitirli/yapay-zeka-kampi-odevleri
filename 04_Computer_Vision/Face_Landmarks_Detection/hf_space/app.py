from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
from PIL import Image, ImageDraw
from torchvision.models import resnet18

KLASOR = Path(__file__).parent
torch.set_num_threads(2)
st.set_page_config(page_title="Yüz Noktaları", layout="centered")
BOYUT = 96


class YuzAgi(nn.Module):
    def __init__(self, onegitilmis=False):
        super().__init__()
        self.onegitilmis = onegitilmis
        self.r = resnet18(weights=None)
        if not onegitilmis:
            self.r.conv1 = nn.Conv2d(1, 64, 7, stride=2, padding=3, bias=False)
        self.r.fc = nn.Linear(512, 136)
        self.register_buffer("ort", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        x = x.float() / 255
        if self.onegitilmis:
            x = (x.repeat(1, 3, 1, 1) - self.ort) / self.std
        else:
            x = (x - 0.5) / 0.5
        return self.r(x)


@st.cache_resource
def modelleri_yukle():
    sonuc = {}
    for ad, dosya in [("Önceden eğitilmiş ResNet18 (benim çözümüm)", "landmarks_resnet18_pretrained.pt"),
                      ("Sıfırdan ResNet18 (linkteki çözümün tekrarı)", "landmarks_resnet18_scratch.pt")]:
        p = torch.load(KLASOR / "models" / dosya, map_location="cpu")
        m = YuzAgi(onegitilmis=p["onegitilmis"])
        m.load_state_dict(p["state_dict"])
        sonuc[ad] = (m.eval(), p["test_nme"])
    return sonuc


def kare_kirp(gri, kutu):
    x, y, w, h = kutu
    kenar = int(round(max(w, h) * 1.5))
    x0 = int(round(x + w / 2 - kenar / 2))
    y0 = int(round(y + h / 2 - kenar / 2))
    kes = gri.crop((x0, y0, x0 + kenar, y0 + kenar)).resize((BOYUT, BOYUT), Image.BILINEAR)
    return kes


modeller = modelleri_yukle()
st.title("Yüzde 68 Nokta Bulma")
st.write("Zafer Acar'ın Yapay Zeka Kampı ödevi. Defter: Face_Landmarks_Detection.ipynb. Model bir yüz fotoğrafında göz, kaş, burun, ağız ve çene hattından 68 noktanın yerini tahmin eder (iBUG 300-W verisi).")
st.info("Fotoğraftaki yüzü önce OpenCV'nin Haar yüz bulucusu bulur ve kırpar, sonra model noktaları tahmin eder. Yüz bulunamazsa tüm fotoğraf kullanılır. Yan dönmüş ya da çok küçük yüzlerde sonuç bozulabilir. Yüklediğiniz fotoğraf sunucuda saklanmaz.")

secilen = st.radio("Model", list(modeller), index=0)
model, nme = modeller[secilen]
st.write(f"Bu modelin testteki NME değeri {nme:.3f} (küçük olan iyi).")

ornekler = sorted((KLASOR / "ornek_gorseller").glob("*.png"))
secenek = ["Kendi fotoğrafımı yükleyeceğim"] + [p.stem for p in ornekler]
secim = st.selectbox("Örnek seç ya da kendi fotoğrafını yükle", secenek)
resim = None
hazir_kirpik = False
if secim == secenek[0]:
    dosya = st.file_uploader("Bir yüz fotoğrafı yükleyin", type=["png", "jpg", "jpeg"])
    if dosya is not None:
        resim = Image.open(dosya).convert("RGB")
else:
    resim = Image.open(KLASOR / "ornek_gorseller" / (secim + ".png")).convert("L").resize((BOYUT, BOYUT))
    hazir_kirpik = True

if resim is not None:
    if hazir_kirpik:
        kes = resim
        bulundu = True
    else:
        gri = resim.convert("L")
        bulucu = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        yuzler = bulucu.detectMultiScale(np.array(gri), 1.1, 5, minSize=(60, 60))
        bulundu = len(yuzler) > 0
        if bulundu:
            kutu = yuzler[np.argmax(yuzler[:, 2] * yuzler[:, 3])]
            kes = kare_kirp(gri, kutu)
        else:
            kes = gri.resize((BOYUT, BOYUT), Image.BILINEAR)
        st.write("Yüz bulundu." if bulundu else "Yüz bulunamadı, tüm fotoğraf kullanıldı.")
    dizi = np.array(kes)[None, None]
    with torch.no_grad():
        nokta = model(torch.from_numpy(dizi)).numpy().reshape(68, 2)
    buyuk = kes.resize((384, 384), Image.BILINEAR).convert("RGB")
    cizim = ImageDraw.Draw(buyuk)
    xy = (nokta + 1) / 2 * 384
    for x, y in xy:
        cizim.ellipse((x - 3, y - 3, x + 3, y + 3), fill=(230, 57, 70))
    s1, s2 = st.columns(2)
    s1.image(kes.resize((384, 384)), caption="Model girdisi (96x96 gri)", width="stretch")
    s2.image(buyuk, caption="Tahmin edilen 68 nokta", width="stretch")
    goz = float(np.linalg.norm(nokta[36] - nokta[45]))
    st.write(f"Tahmin edilen dış göz köşeleri arası uzaklık (normalize birim): {goz:.2f}")
    st.dataframe(pd.DataFrame(xy.round(1), columns=["x (piksel)", "y (piksel)"]).rename_axis("Nokta"), height=200)
