from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

KLASOR = Path(__file__).parent
torch.set_num_threads(2)
st.set_page_config(page_title="CIFAR-10 Görüntü Sınıflandırma", layout="centered")
TR = {"airplane": "uçak", "automobile": "otomobil", "bird": "kuş", "cat": "kedi", "deer": "geyik",
      "dog": "köpek", "frog": "kurbağa", "horse": "at", "ship": "gemi", "truck": "kamyon"}


class LinkAgi(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 6, 5)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(6, 16, 5)
        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 10)

    def forward(self, x):
        x = (x.float() / 255 - 0.5) / 0.5
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.flatten(1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


def blok(giris, cikis):
    return nn.Sequential(
        nn.Conv2d(giris, cikis, 3, padding=1, bias=False), nn.BatchNorm2d(cikis), nn.ReLU(),
        nn.Conv2d(cikis, cikis, 3, padding=1, bias=False), nn.BatchNorm2d(cikis), nn.ReLU(),
        nn.MaxPool2d(2), nn.Dropout(0.2))


class KendiAgim(nn.Module):
    def __init__(self):
        super().__init__()
        self.govde = nn.Sequential(blok(3, 32), blok(32, 64), blok(64, 128), nn.Flatten(), nn.Dropout(0.3))
        self.cikis = nn.Linear(128 * 4 * 4, 10)

    def forward(self, x):
        x = (x.float() / 255 - 0.5) / 0.5
        if self.training:
            cevir = torch.rand(x.shape[0], 1, 1, 1) < 0.5
            x = torch.where(cevir, x.flip(3), x)
            x = F.pad(x, (4, 4, 4, 4), mode="reflect")
            i, j = int(torch.randint(0, 9, (1,))), int(torch.randint(0, 9, (1,)))
            x = x[:, :, i:i + 32, j:j + 32]
        return self.cikis(self.govde(x))


@st.cache_resource
def modelleri_yukle():
    link = torch.load(KLASOR / "models" / "cifar10_lenet_link.pt", map_location="cpu")
    kendi = torch.load(KLASOR / "models" / "cifar10_cnn.pt", map_location="cpu")
    m1, m2 = LinkAgi(), KendiAgim()
    m1.load_state_dict(link["state_dict"])
    m2.load_state_dict(kendi["state_dict"])
    return m1.eval(), m2.eval(), link, kendi


def tahmin(model, dizi):
    with torch.no_grad():
        return F.softmax(model(torch.from_numpy(dizi[None])), dim=1)[0].numpy()


m1, m2, link, kendi = modelleri_yukle()
siniflar = kendi["siniflar"]

st.title("CIFAR-10 Görüntü Sınıflandırma")
st.write("Zafer Acar'ın Yapay Zeka Kampı ödevi. Defter: Image_Classification_PyTorch.ipynb. İki model yan yana çalışır: linkteki küçük LeNet tipi ağ ve benim eğittiğim CNN.")
st.write(f"Test doğruluğu: link tekrarı yüzde {link['test_dogrulugu'] * 100:.1f}, benim ağım yüzde {kendi['test_dogrulugu'] * 100:.1f}.")
st.info("Modeller 32x32 piksellik fotoğrafla eğitildi. Yüklediğiniz görsel 32x32'ye küçültülür. Uçak, otomobil, kuş, kedi, geyik, köpek, kurbağa, at, gemi ve kamyon dışındaki nesnelerde sonuç anlamsız olur.")

ornekler = sorted((KLASOR / "ornek_gorseller").glob("*.png"))
secenek = ["Kendi görselimi yükleyeceğim"] + [p.stem for p in ornekler]
secim = st.selectbox("Örnek seç ya da kendi görselini yükle", secenek)
resim = None
if secim == secenek[0]:
    dosya = st.file_uploader("Bir fotoğraf yükleyin", type=["png", "jpg", "jpeg"])
    if dosya is not None:
        resim = Image.open(dosya).convert("RGB")
else:
    resim = Image.open(KLASOR / "ornek_gorseller" / (secim + ".png")).convert("RGB")

if resim is not None:
    st.image(resim, caption="Girdi", width=200)
    dizi = np.array(resim.resize((32, 32), Image.BOX)).transpose(2, 0, 1)
    sol, sag = st.columns(2)
    for kolon, ad, model in [(sol, "Linkteki ağ (LeNet tipi)", m1), (sag, "Benim ağım (CNN)", m2)]:
        p = tahmin(model, dizi)
        en = int(p.argmax())
        kolon.subheader(ad)
        kolon.metric("Tahmin", f"{TR[siniflar[en]]} ({siniflar[en]})", f"yüzde {p[en] * 100:.1f}")
        tablo = pd.DataFrame({"Sınıf": [TR[s] for s in siniflar], "Olasılık": p}).set_index("Sınıf")
        kolon.bar_chart(tablo)
