import os, gzip, urllib.request, math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

URL = "https://storage.googleapis.com/cvdf-datasets/mnist/"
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
        yol = os.path.join(klasor, "mn_" + ad + ".gz")
        if not os.path.exists(yol):
            req = urllib.request.Request(URL + ad + ".gz", headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=60) as r, open(yol, "wb") as f:
                f.write(r.read())
        out[k] = _oku(yol, k.startswith("x"))
    return out["xe"], out["ye"].astype("int64"), out["xt"], out["yt"].astype("int64")


def tensor(x):
    return torch.from_numpy(x.astype("float32") / 255.0)


# ---------- Tek görsel üzerinde dönüşümler (0 ile 1 arasında float dizi, yükseklik x genişlik x 3) ----------
def rgb_hsv(a):
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    mx = a.max(-1); mn = a.min(-1); d = mx - mn
    h = np.zeros_like(mx)
    m = d > 1e-12
    rc = np.where(m & (mx == r), ((g - b) / np.where(m, d, 1)) % 6, 0)
    gc = np.where(m & (mx == g) & (mx != r), (b - r) / np.where(m, d, 1) + 2, 0)
    bc = np.where(m & (mx == b) & (mx != r) & (mx != g), (r - g) / np.where(m, d, 1) + 4, 0)
    h = (rc + gc + bc) / 6.0
    s = np.where(mx > 1e-12, d / np.where(mx > 1e-12, mx, 1), 0)
    return np.stack([h, s, mx], -1)


def hsv_rgb(a):
    h, s, v = a[..., 0], a[..., 1], a[..., 2]
    i = np.floor(h * 6).astype(int) % 6
    f = h * 6 - np.floor(h * 6)
    p = v * (1 - s); q = v * (1 - f * s); t = v * (1 - (1 - f) * s)
    r = np.choose(i, [v, q, p, p, t, v]); g = np.choose(i, [t, v, v, q, p, p]); b = np.choose(i, [p, p, t, v, v, q])
    return np.stack([r, g, b], -1)


def yatay_cevir(a):
    return a[:, ::-1, :]


def gri(a):
    g = (a * np.array([0.2989, 0.5870, 0.1140])).sum(-1, keepdims=True)
    return np.repeat(g, 3, -1)


def doygunluk(a, kat=3.0):
    h = rgb_hsv(a)
    h[..., 1] = np.clip(h[..., 1] * kat, 0, 1)
    return hsv_rgb(h)


def parlaklik(a, delta=0.4):
    return np.clip(a + delta, 0, 1)


def dondur90(a, kez=1):
    return np.rot90(a, kez)


def merkez_kirp(a, oran=0.5):
    h, w = a.shape[:2]
    nh, nw = int(h * oran), int(w * oran)
    t, l = (h - nh) // 2, (w - nw) // 2
    return a[t:t + nh, l:l + nw]


# ---------- MNIST ----------
def alt_kume(xe, ye, n=2048, dogrulama=2000):
    """İlk n eğitim örneği eğitim, eğitim kümesinin son 'dogrulama' örneği doğrulama olur. Test ayrı kalır."""
    return xe[:n], ye[:n], xe[-dogrulama:], ye[-dogrulama:]


def model_kur(gizli=4096):
    return nn.Sequential(nn.Flatten(), nn.Linear(784, gizli), nn.ReLU(), nn.Linear(gizli, gizli), nn.ReLU(), nn.Linear(gizli, 10))


def parametre_sayisi(m):
    return int(sum(p.numel() for p in m.parameters()))


def link_artir(x, g):
    """Linkteki yöntem: 34x34'e sıfırla doldur, rastgele 28x28 kırp, parlaklığa rastgele 0,5'e kadar ekle."""
    n = x.shape[0]
    p = F.pad(x, (3, 3, 3, 3))
    ust = torch.randint(0, 7, (n,), generator=g); sol = torch.randint(0, 7, (n,), generator=g)
    ar = torch.arange(28)
    sat = (ust[:, None] + ar[None, :])[:, :, None]
    sut = (sol[:, None] + ar[None, :])[:, None, :]
    k = p[torch.arange(n)[:, None, None], sat, sut]
    d = (torch.rand(n, generator=g) * 2 - 1) * 0.5
    return k + d[:, None, None]


def benim_artir(x, g, aci=12.0, olcek=0.1, kayma=2.0):
    """Benim yöntemim: küçük döndürme, ölçek ve kaydırma (afin), ardından 0 ile 1 arasına kırpma. Parlaklık değişimi yok."""
    n = x.shape[0]
    a = (torch.rand(n, generator=g) * 2 - 1) * aci * math.pi / 180
    s = 1 + (torch.rand(n, generator=g) * 2 - 1) * olcek
    tx = (torch.rand(n, generator=g) * 2 - 1) * kayma * 2 / 28
    ty = (torch.rand(n, generator=g) * 2 - 1) * kayma * 2 / 28
    cos, sin = torch.cos(a) / s, torch.sin(a) / s
    teta = torch.stack([torch.stack([cos, -sin, tx], 1), torch.stack([sin, cos, ty], 1)], 1)
    izgara = F.affine_grid(teta, (n, 1, 28, 28), align_corners=False)
    y = F.grid_sample(x[:, None], izgara, mode="bilinear", padding_mode="zeros", align_corners=False)
    return y[:, 0].clamp(0, 1)


@torch.no_grad()
def basari(m, x, y, parti=2000):
    m.eval()
    dogru = 0; kayip = 0.0
    for i in range(0, len(x), parti):
        c = m(x[i:i + parti])
        dogru += int((c.argmax(1) == y[i:i + parti]).sum())
        kayip += float(F.cross_entropy(c, y[i:i + parti], reduction="sum"))
    return dogru / len(x), kayip / len(x)


def egit(m, xe, ye, xd, yd, artir, epoch=50, parti=64, tohum=0, lr=1e-3):
    g = torch.Generator().manual_seed(tohum)
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    gecmis = {"egitim_dogruluk": [], "egitim_kayip": [], "dogrulama_dogruluk": [], "dogrulama_kayip": []}
    n = len(xe)
    for e in range(epoch):
        m.train()
        sira = torch.randperm(n, generator=g)
        top, dog = 0.0, 0
        for i in range(0, n, parti):
            idx = sira[i:i + parti]
            xb = xe[idx]
            if artir is not None:
                xb = artir(xb, g)
            opt.zero_grad()
            c = m(xb)
            k = F.cross_entropy(c, ye[idx])
            k.backward()
            opt.step()
            top += float(k.detach()) * len(idx)
            dog += int((c.argmax(1) == ye[idx]).sum())
        da, dk = basari(m, xd, yd)
        gecmis["egitim_dogruluk"].append(dog / n); gecmis["egitim_kayip"].append(top / n)
        gecmis["dogrulama_dogruluk"].append(da); gecmis["dogrulama_kayip"].append(dk)
    return gecmis


def kaydet(m, yol, gizli, yari=False, **ek):
    sd = {k: (v.half() if yari else v) for k, v in m.state_dict().items()}
    torch.save({"state_dict": sd, "gizli": gizli, **ek}, yol)


def yukle(yol):
    d = torch.load(yol, map_location="cpu")
    m = model_kur(d["gizli"])
    m.load_state_dict({k: v.float() for k, v in d["state_dict"].items()})
    m.eval()
    return m, d


# ---------- defter için yardımcılar (döngüler burada, defter sade kalır) ----------
def kedi_oku(yol="veri/chelsea_cat.png"):
    from PIL import Image
    return np.asarray(Image.open(yol).convert("RGB")).astype("float64") / 255.0


def kedi_izgara(kedi):
    import matplotlib.pyplot as plt
    adlar = ["Orijinal", "Yatay çevirme", "Gri ton", "Doygunluk x 3", "Parlaklık artı 0,4", "90 derece döndürme", "Merkezden yarı boy kırpma", "Gri ton, çevrilmiş"]
    resimler = [kedi, yatay_cevir(kedi), gri(kedi), doygunluk(kedi, 3.0), parlaklik(kedi, 0.4), dondur90(kedi, 1), merkez_kirp(kedi, 0.5), yatay_cevir(gri(kedi))]
    fig, ek = plt.subplots(2, 4, figsize=(13, 6))
    for e, r, ad in zip(ek.ravel(), resimler, adlar):
        e.imshow(np.clip(r, 0, 1)); e.set_title(ad, fontsize=10); e.axis("off")
    plt.tight_layout()
    plt.show()


def rakam_izgara(x, y, adet=8, tohum=0):
    import matplotlib.pyplot as plt
    g = torch.Generator().manual_seed(tohum)
    xb = x[:adet]
    li = link_artir(xb, g).clamp(0, 1)
    be = benim_artir(xb, g)
    fig, ek = plt.subplots(3, adet, figsize=(1.6 * adet, 5.2))
    for j in range(adet):
        for i, (r, ad) in enumerate(((xb, "Orijinal"), (li, "Link artırma"), (be, "Benim artırma"))):
            ek[i, j].imshow(r[j], cmap="gray", vmin=0, vmax=1); ek[i, j].axis("off")
            if j == 0:
                ek[i, j].set_title(ad, fontsize=9, loc="left")
    plt.tight_layout()
    plt.show()


def egri_ciz(gecmisler, adlar):
    import matplotlib.pyplot as plt
    fig, ek = plt.subplots(1, 2, figsize=(11, 4))
    renk = ["tab:blue", "tab:orange", "tab:green"]
    for i, (g, ad) in enumerate(zip(gecmisler, adlar)):
        ek[0].plot(g["egitim_dogruluk"], "--", color=renk[i], label=ad + " eğitim")
        ek[0].plot(g["dogrulama_dogruluk"], color=renk[i], label=ad + " doğrulama")
        ek[1].plot(g["egitim_kayip"], "--", color=renk[i], label=ad + " eğitim")
        ek[1].plot(g["dogrulama_kayip"], color=renk[i], label=ad + " doğrulama")
    ek[0].set_title("Doğruluk"); ek[1].set_title("Kayıp")
    ek[0].set_xlabel("Epoch"); ek[1].set_xlabel("Epoch")
    ek[0].legend(fontsize=7); ek[1].legend(fontsize=7)
    plt.tight_layout()
    plt.show()


def cok_tohum(tohumlar, gizli, xe, ye, xd, yd, xt, yt, epoch=50):
    """Her tohum için üç koşulu eğitir: artırmasız, link artırması, benim artırmam. Birinci tohumun modellerini de döndürür."""
    import pandas as pd
    satir = []
    ilk = {}
    for t in tohumlar:
        for ad, f in (("Artırmasız", None), ("Link artırması", link_artir), ("Benim artırmam", benim_artir)):
            torch.manual_seed(t)
            m = model_kur(gizli)
            g = egit(m, xe, ye, xd, yd, f, epoch, 64, t)
            da, _ = basari(m, xd, yd)
            ta, tk = basari(m, xt, yt)
            satir.append({"tohum": t, "yöntem": ad, "dogrulama_dogruluk": da, "test_dogruluk": ta, "test_kayip": tk, "egitim_dogruluk": g["egitim_dogruluk"][-1]})
            if t == tohumlar[0]:
                ilk[ad] = m
    return pd.DataFrame(satir), ilk
