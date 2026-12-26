import os, gzip, urllib.request, time
import numpy as np
import torch
import torch.nn as nn

SINIFLAR = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]
URL = "https://github.com/zalandoresearch/fashion-mnist/raw/master/data/fashion/"
DOSYALAR = {"xe": "train-images-idx3-ubyte", "ye": "train-labels-idx1-ubyte", "xt": "t10k-images-idx3-ubyte", "yt": "t10k-labels-idx1-ubyte"}


def _oku(yol, resim):
    with gzip.open(yol, "rb") as f:
        b = f.read()
    if resim:
        return np.frombuffer(b, np.uint8, offset=16).reshape(-1, 28, 28)
    return np.frombuffer(b, np.uint8, offset=8)


def veri_oku(klasor="veri"):
    os.makedirs(klasor, exist_ok=True)
    out = {}
    for k, ad in DOSYALAR.items():
        yol = os.path.join(klasor, "fm_" + ad + ".gz")
        if not os.path.exists(yol):
            req = urllib.request.Request(URL + ad + ".gz", headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=60) as r, open(yol, "wb") as f:
                f.write(r.read())
        out[k] = _oku(yol, k.startswith("x"))
    return out["xe"], out["ye"].astype("int64"), out["xt"], out["yt"].astype("int64")


def tensor(x):
    return torch.from_numpy(x.astype("float32") / 255.0)


def glorot(m):
    if isinstance(m, nn.Linear):
        nn.init.xavier_uniform_(m.weight)
        nn.init.zeros_(m.bias)


def link_model():
    m = nn.Sequential(nn.Flatten(), nn.Linear(784, 300), nn.ReLU(), nn.Linear(300, 100), nn.ReLU(), nn.Linear(100, 10))
    m.apply(glorot)
    return m


def benim_model(gizli1=512, gizli2=256, dropout=0.3):
    m = nn.Sequential(nn.Flatten(),
                      nn.Linear(784, gizli1), nn.BatchNorm1d(gizli1), nn.ReLU(), nn.Dropout(dropout),
                      nn.Linear(gizli1, gizli2), nn.BatchNorm1d(gizli2), nn.ReLU(), nn.Dropout(dropout),
                      nn.Linear(gizli2, 10))
    return m


def parametre_sayisi(m):
    return int(sum(p.numel() for p in m.parameters()))


@torch.no_grad()
def tahmin(m, x, parti=2000):
    m.eval()
    cikti = []
    for i in range(0, len(x), parti):
        cikti.append(torch.softmax(m(x[i:i + parti]), 1))
    return torch.cat(cikti)


def basari(m, x, y):
    p = tahmin(m, x)
    kayip = float(-torch.log(p[torch.arange(len(y)), y] + 1e-12).mean())
    return float((p.argmax(1) == y).float().mean()), kayip


def egit(m, opt, xe, ye, xd, yd, epoch, parti, tohum, zamanlayici=None, en_iyiyi_sec=False):
    g = torch.Generator().manual_seed(tohum)
    gecmis = {"egitim_kayip": [], "egitim_dogruluk": [], "dogrulama_kayip": [], "dogrulama_dogruluk": []}
    en_iyi = (-1.0, None, 0)
    kayip_fn = nn.CrossEntropyLoss()
    n = len(xe)
    for e in range(epoch):
        m.train()
        sira = torch.randperm(n, generator=g)
        toplam, dogru = 0.0, 0
        for i in range(0, n, parti):
            idx = sira[i:i + parti]
            if len(idx) < 2:
                continue
            opt.zero_grad()
            c = m(xe[idx])
            k = kayip_fn(c, ye[idx])
            k.backward()
            opt.step()
            if zamanlayici is not None:
                zamanlayici.step()
            toplam += float(k.detach()) * len(idx)
            dogru += int((c.argmax(1) == ye[idx]).sum())
        da, dk = basari(m, xd, yd)
        gecmis["egitim_kayip"].append(toplam / n)
        gecmis["egitim_dogruluk"].append(dogru / n)
        gecmis["dogrulama_kayip"].append(dk)
        gecmis["dogrulama_dogruluk"].append(da)
        if da > en_iyi[0]:
            en_iyi = (da, {k2: v.clone() for k2, v in m.state_dict().items()}, e + 1)
    if en_iyiyi_sec:
        m.load_state_dict(en_iyi[1])
    gecmis["en_iyi_epoch"] = en_iyi[2]
    return gecmis


def kaydet(m, yol, **ek):
    torch.save({"state_dict": m.state_dict(), **ek}, yol)


def yukle(yol, tur):
    d = torch.load(yol, map_location="cpu")
    m = link_model() if tur == "link" else benim_model()
    m.load_state_dict(d["state_dict"])
    m.eval()
    return m, d


def sinif_raporu(y, tahmin_sinif):
    sonuc = []
    for s in range(10):
        tp = int(((tahmin_sinif == s) & (y == s)).sum())
        fp = int(((tahmin_sinif == s) & (y != s)).sum())
        fn = int(((tahmin_sinif != s) & (y == s)).sum())
        kesinlik = tp / max(tp + fp, 1)
        duyarlilik = tp / max(tp + fn, 1)
        f1 = 2 * kesinlik * duyarlilik / max(kesinlik + duyarlilik, 1e-12)
        sonuc.append((SINIFLAR[s], round(kesinlik, 4), round(duyarlilik, 4), round(f1, 4)))
    return sonuc


def karisiklik(y, p):
    k = np.zeros((10, 10), dtype=int)
    np.add.at(k, (y, p), 1)
    return k


def link_calistir(tohum, xe, ye, xd, yd):
    torch.manual_seed(tohum)
    m = link_model()
    opt = torch.optim.SGD(m.parameters(), lr=0.01)
    g = egit(m, opt, xe, ye, xd, yd, 30, 32, tohum)
    return m, g


def benim_calistir(tohum, xe, ye, xd, yd):
    torch.manual_seed(tohum)
    m = benim_model()
    opt = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=1e-4)
    adim = 40 * ((len(xe) + 127) // 128)
    zam = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=adim)
    g = egit(m, opt, xe, ye, xd, yd, 40, 128, tohum, zam, True)
    return m, g


def coklu_tohum(tohumlar, xe, ye, xd, yd, xt, yt):
    import pandas as pd
    satir = []
    for t in tohumlar:
        for ad, f in (("link", link_calistir), ("benim", benim_calistir)):
            m, g = f(t, xe, ye, xd, yd)
            a, k = basari(m, xt, yt)
            satir.append({"tohum": t, "model": ad, "test_dogruluk": a, "test_kayip": k, "dogrulama_dogruluk": g["dogrulama_dogruluk"][-1] if ad == "link" else max(g["dogrulama_dogruluk"])})
    return pd.DataFrame(satir)


# ---------- çizim yardımcıları (matplotlib yalnızca defterde gerekir) ----------
def ornek_izgara(x, y, adet=10, ad="ornek.png"):
    import matplotlib.pyplot as plt
    fig, eksen = plt.subplots(2, 5, figsize=(10, 4.4))
    for i in range(adet):
        s = int(np.where(y == i)[0][0])
        eksen[i // 5, i % 5].imshow(x[s], cmap="gray")
        eksen[i // 5, i % 5].set_title(SINIFLAR[i], fontsize=10)
        eksen[i // 5, i % 5].axis("off")
    plt.tight_layout()
    plt.show()


def egri_ciz(gecmisler, adlar):
    import matplotlib.pyplot as plt
    fig, eksen = plt.subplots(1, 2, figsize=(11, 4))
    renk = ["tab:blue", "tab:orange", "tab:green"]
    for i, (g, ad) in enumerate(zip(gecmisler, adlar)):
        eksen[0].plot(g["egitim_dogruluk"], color=renk[i], linestyle="--", label=ad + " eğitim")
        eksen[0].plot(g["dogrulama_dogruluk"], color=renk[i], label=ad + " doğrulama")
        eksen[1].plot(g["egitim_kayip"], color=renk[i], linestyle="--", label=ad + " eğitim")
        eksen[1].plot(g["dogrulama_kayip"], color=renk[i], label=ad + " doğrulama")
    eksen[0].set_title("Doğruluk"); eksen[1].set_title("Kayıp")
    eksen[0].set_xlabel("Epoch"); eksen[1].set_xlabel("Epoch")
    eksen[0].legend(); eksen[1].legend()
    plt.tight_layout()
    plt.show()


def karisiklik_ciz(k, baslik):
    import matplotlib.pyplot as plt
    fig, ek = plt.subplots(figsize=(7.5, 6.5))
    im = ek.imshow(k, cmap="Blues")
    ek.set_xticks(range(10)); ek.set_yticks(range(10))
    ek.set_xticklabels(SINIFLAR, rotation=60, ha="right", fontsize=8); ek.set_yticklabels(SINIFLAR, fontsize=8)
    for i in range(10):
        for j in range(10):
            ek.text(j, i, str(k[i, j]), ha="center", va="center", fontsize=7, color="white" if k[i, j] > k.max() / 2 else "black")
    ek.set_xlabel("Tahmin"); ek.set_ylabel("Gerçek"); ek.set_title(baslik)
    plt.tight_layout()
    plt.show()


def tahmin_ciz(x, y, p_link, p_benim, sira):
    import matplotlib.pyplot as plt
    fig, eksen = plt.subplots(1, len(sira), figsize=(3 * len(sira), 3.4))
    for e, s in zip(eksen, sira):
        e.imshow(x[s], cmap="gray"); e.axis("off")
        e.set_title("Gerçek: " + SINIFLAR[y[s]] + "\nLink: " + SINIFLAR[int(p_link[s])] + "\nBenim: " + SINIFLAR[int(p_benim[s])], fontsize=8)
    plt.tight_layout()
    plt.show()
