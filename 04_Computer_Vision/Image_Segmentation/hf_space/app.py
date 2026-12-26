from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
from PIL import Image
from torchvision.models import mobilenet_v2

KLASOR = Path(__file__).parent
torch.set_num_threads(2)
st.set_page_config(page_title="Evcil Hayvan Bölütleme", layout="centered")


def yukselt(girdi, cikti):
    return nn.Sequential(nn.ConvTranspose2d(girdi, cikti, 3, stride=2, padding=1, output_padding=1, bias=False),
                         nn.BatchNorm2d(cikti), nn.ReLU())


class UNet(nn.Module):
    def __init__(self, onegitilmis=True):
        super().__init__()
        self.f = mobilenet_v2(weights="IMAGENET1K_V1" if onegitilmis else None).features[:18]
        self.f.requires_grad_(False)
        self.u1 = yukselt(320, 512)
        self.u2 = yukselt(512 + 576, 256)
        self.u3 = yukselt(256 + 192, 128)
        self.u4 = yukselt(128 + 144, 64)
        self.son = nn.ConvTranspose2d(64 + 96, 3, 3, stride=2, padding=1, output_padding=1)
        self.register_buffer("ort", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def encoder(self, x):
        f = self.f
        a = f[:2](x)
        s1 = f[2].conv[0](a)
        b = f[2].conv[1:](s1)
        c = f[3](b)
        s2 = f[4].conv[0](c)
        d = f[4].conv[1:](s2)
        e = f[5:7](d)
        s3 = f[7].conv[0](e)
        g = f[7].conv[1:](s3)
        h = f[8:14](g)
        s4 = f[14].conv[0](h)
        i = f[14].conv[1:](s4)
        cikis = f[15:18](i)
        return s1, s2, s3, s4, cikis

    def forward(self, x):
        x = (x.float() / 255 - self.ort) / self.std
        with torch.no_grad():
            s1, s2, s3, s4, z = self.encoder(x)
        z = torch.cat([self.u1(z), s4], 1)
        z = torch.cat([self.u2(z), s3], 1)
        z = torch.cat([self.u3(z), s2], 1)
        z = torch.cat([self.u4(z), s1], 1)
        return self.son(z)


@st.cache_resource
def model_yukle():
    paket = torch.load(KLASOR / "models" / "pets_unet.pt", map_location="cpu")
    m = UNet(onegitilmis=False)
    m.load_state_dict(paket["state_dict"])
    return m.eval(), paket


model, paket = model_yukle()
st.title("Evcil Hayvan Görüntü Bölütleme")
st.write("Zafer Acar'ın Yapay Zeka Kampı ödevi. Defter: Image_Segmentation.ipynb. Model fotoğraftaki her pikseli hayvan, arka plan ya da hayvanın kenarı olarak ayırır (Oxford-IIIT Pet verisi, U-Net ve MobileNetV2 encoder).")
st.write(f"Test sonucu: piksel doğruluğu yüzde {paket['piksel_dogruluk'] * 100:.1f}, ortalama IoU {paket['miou']:.3f}.")
st.info("Model kedi ve köpek fotoğraflarıyla eğitildi. Başka nesnelerde maske anlamlı olmayabilir. Görsel 128x128'e küçültülerek işlenir.")

ornekler = sorted((KLASOR / "ornek_gorseller").glob("*.jpg"))
secenek = ["Kendi görselimi yükleyeceğim"] + [p.stem for p in ornekler]
secim = st.selectbox("Örnek seç ya da kendi görselini yükle", secenek)
resim = None
if secim == secenek[0]:
    dosya = st.file_uploader("Bir kedi ya da köpek fotoğrafı yükleyin", type=["png", "jpg", "jpeg"])
    if dosya is not None:
        resim = Image.open(dosya).convert("RGB")
else:
    resim = Image.open(KLASOR / "ornek_gorseller" / (secim + ".jpg")).convert("RGB")

if resim is not None:
    kucuk = np.array(resim.resize((128, 128), Image.BILINEAR)).transpose(2, 0, 1)
    with torch.no_grad():
        cikti = model(torch.from_numpy(kucuk[None]))
    maske = cikti.argmax(1)[0].numpy()
    renkler = np.array([[230, 57, 70], [29, 53, 87], [255, 209, 102]], dtype="uint8")
    renkli = renkler[maske]
    bindirme = (0.55 * kucuk.transpose(1, 2, 0) + 0.45 * renkli).astype("uint8")
    s1, s2, s3 = st.columns(3)
    s1.image(kucuk.transpose(1, 2, 0), caption="Girdi (128x128)", width="stretch")
    s2.image(renkli, caption="Maske: kırmızı hayvan, lacivert arka plan, sarı kenar", width="stretch")
    s3.image(bindirme, caption="Bindirme", width="stretch")
    oran = np.bincount(maske.ravel(), minlength=3) / maske.size * 100
    st.dataframe(pd.DataFrame({"Sınıf": ["Hayvan", "Arka plan", "Kenar"], "Piksel yüzdesi": oran.round(1)}), hide_index=True)
