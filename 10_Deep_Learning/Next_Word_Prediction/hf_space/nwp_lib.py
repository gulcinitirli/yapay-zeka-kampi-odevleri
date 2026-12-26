import re, os, json, time, urllib.request
import numpy as np
import torch
import torch.nn as nn

URL = "https://sherlock-holm.es/stories/plain-text/advs.txt"


def metin_oku(yol="veri/advs.txt"):
    os.makedirs(os.path.dirname(yol) or ".", exist_ok=True)
    if not os.path.exists(yol):
        req = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=60) as r, open(yol, "wb") as f:
            f.write(r.read())
    with open(yol, encoding="utf-8") as f:
        return f.read()


# Keras Tokenizer ile aynı süzgeç: noktalama atılır, harfler küçültülür, kesme işareti kalır
SUZGEC = re.compile(r"[!\"#$%&()*+,\-./:;<=>?@\[\\\]^_`{|}~\t\n]")


def kelimele(satir):
    return SUZGEC.sub(" ", satir.lower()).split()


def satirlar_hazirla(metin):
    sonuc = []
    for s in metin.split("\n"):
        k = kelimele(s)
        if len(k) > 0:
            sonuc.append(k)
    return sonuc


def blok_ayir(satirlar, blok=20, oranlar=(0.8, 0.1, 0.1), tohum=42):
    n_blok = (len(satirlar) + blok - 1) // blok
    rng = np.random.RandomState(tohum)
    sira = rng.permutation(n_blok)
    a = int(n_blok * oranlar[0]); b = int(n_blok * (oranlar[0] + oranlar[1]))
    atama = np.zeros(n_blok, dtype=int)
    atama[sira[a:b]] = 1
    atama[sira[b:]] = 2
    parcalar = [[], [], []]
    for i, s in enumerate(satirlar):
        parcalar[atama[i // blok]].append(s)
    return parcalar


def sozluk_kur(egitim_satirlari):
    sayim = {}
    for s in egitim_satirlari:
        for k in s:
            sayim[k] = sayim.get(k, 0) + 1
    kelimeler = sorted(sayim, key=lambda k: (-sayim[k], k))
    idx = {"<pad>": 0, "<unk>": 1}
    for k in kelimeler:
        idx[k] = len(idx)
    return idx, sayim


def dizi_uret(satirlar, idx, maks_uzunluk=None):
    """Her satırın tüm ön eklerini (n-gram) üretir. Son kelime hedeftir. Önce dolgu (pre padding)."""
    unk = idx["<unk>"]
    diziler = []
    for s in satirlar:
        ids = [idx.get(k, unk) for k in s]
        for j in range(2, len(ids) + 1):
            diziler.append(ids[:j])
    uz = max(len(d) for d in diziler) if maks_uzunluk is None else maks_uzunluk
    X = np.zeros((len(diziler), uz - 1), dtype=np.int64)
    y = np.zeros(len(diziler), dtype=np.int64)
    for i, d in enumerate(diziler):
        d = d[-uz:]
        girdi = d[:-1]
        X[i, uz - 1 - len(girdi):] = girdi
        y[i] = d[-1]
    return X, y, uz


class LinkLSTM(nn.Module):
    """Linkteki model: Embedding(100), LSTM(150), Dense softmax."""
    def __init__(self, sozluk, gom=100, gizli=150):
        super().__init__()
        self.emb = nn.Embedding(sozluk, gom, padding_idx=0)
        self.lstm = nn.LSTM(gom, gizli, batch_first=True)
        self.out = nn.Linear(gizli, sozluk)

    def forward(self, x):
        h, _ = self.lstm(self.emb(x))
        return self.out(h[:, -1])


class BenimLSTM(nn.Module):
    """Benim modelim: Embedding(256) + dropout, LSTM(256), çıkış katmanı gömmeyle ağırlık paylaşımlı."""
    def __init__(self, sozluk, boyut=256, dropout=0.3):
        super().__init__()
        self.emb = nn.Embedding(sozluk, boyut, padding_idx=0)
        self.d1 = nn.Dropout(dropout)
        self.lstm = nn.LSTM(boyut, boyut, batch_first=True)
        self.d2 = nn.Dropout(dropout)
        self.bias = nn.Parameter(torch.zeros(sozluk))
        nn.init.normal_(self.emb.weight, 0.0, 0.05)
        with torch.no_grad():
            self.emb.weight[0].zero_()

    def forward(self, x):
        h, _ = self.lstm(self.d1(self.emb(x)))
        return self.d2(h[:, -1]) @ self.emb.weight.T + self.bias


def parametre_sayisi(m):
    return int(sum(p.numel() for p in m.parameters()))


@torch.no_grad()
def olc(m, X, y, parti=2048):
    m.eval()
    top1 = top3 = top5 = 0
    nll = 0.0
    for i in range(0, len(X), parti):
        c = m(X[i:i + parti]); yy = y[i:i + parti]
        c[:, 0] = -1e9
        lp = torch.log_softmax(c, 1)
        nll += float(-lp[torch.arange(len(yy)), yy].sum())
        en = lp.topk(5, 1).indices
        top1 += int((en[:, 0] == yy).sum())
        top3 += int((en[:, :3] == yy[:, None]).any(1).sum())
        top5 += int((en == yy[:, None]).any(1).sum())
    n = len(X)
    return {"top1": top1 / n, "top3": top3 / n, "top5": top5 / n, "kayip": nll / n, "perplexity": float(np.exp(nll / n))}


def egit(m, opt, Xe, ye, Xd, yd, epoch, parti, tohum, en_iyiyi_sec=True, kirpma=5.0):
    g = torch.Generator().manual_seed(tohum)
    kayip_fn = nn.CrossEntropyLoss()
    gecmis = {"egitim_kayip": [], "egitim_top1": [], "dogrulama_kayip": [], "dogrulama_top1": [], "dogrulama_perplexity": []}
    en_iyi = (1e9, None, 0)
    n = len(Xe)
    for e in range(epoch):
        m.train()
        sira = torch.randperm(n, generator=g)
        top, dog = 0.0, 0
        for i in range(0, n, parti):
            idx = sira[i:i + parti]
            opt.zero_grad()
            c = m(Xe[idx])
            k = kayip_fn(c, ye[idx])
            k.backward()
            nn.utils.clip_grad_norm_(m.parameters(), kirpma)
            opt.step()
            top += float(k.detach()) * len(idx)
            dog += int((c.argmax(1) == ye[idx]).sum())
        r = olc(m, Xd, yd)
        gecmis["egitim_kayip"].append(top / n)
        gecmis["egitim_top1"].append(dog / n)
        gecmis["dogrulama_kayip"].append(r["kayip"])
        gecmis["dogrulama_top1"].append(r["top1"])
        gecmis["dogrulama_perplexity"].append(r["perplexity"])
        if r["kayip"] < en_iyi[0]:
            en_iyi = (r["kayip"], {k2: v.clone() for k2, v in m.state_dict().items()}, e + 1)
    if en_iyiyi_sec:
        m.load_state_dict(en_iyi[1])
    gecmis["en_iyi_epoch"] = en_iyi[2]
    return gecmis


def bigram_kur(Xe, ye, sozluk):
    """Önceki kelimeye bakan sayım modeli (taban çizgisi). Eklemeli düzgünleştirme ile."""
    onceki = Xe[:, -1].numpy()
    hedef = ye.numpy()
    sayim = np.zeros((sozluk, sozluk), dtype=np.float32)
    np.add.at(sayim, (onceki, hedef), 1.0)
    tekli = np.bincount(hedef, minlength=sozluk).astype(np.float32)
    return sayim, tekli


def bigram_olc(sayim, tekli, X, y, lam=0.1, alfa=0.5):
    """Önceki kelimenin satırı ile tekli dağılımı karıştırır: p = (c(w1,w) + lam*V*pu(w)) / (c(w1) + lam*V)."""
    V = sayim.shape[0]
    pu = (tekli + alfa) / (tekli.sum() + alfa * V)
    pu[0] = 0
    pu = pu / pu.sum()
    onceki = X[:, -1].numpy(); hedef = y.numpy()
    top1 = top3 = top5 = 0; nll = 0.0
    for i in range(0, len(onceki), 2000):
        o = onceki[i:i + 2000]; h = hedef[i:i + 2000]
        s = sayim[o]
        p = (s + lam * V * pu[None, :]) / (s.sum(1, keepdims=True) + lam * V)
        p[:, 0] = 0
        p = p / p.sum(1, keepdims=True)
        nll += float(-np.log(p[np.arange(len(h)), h] + 1e-12).sum())
        en = np.argsort(-p, axis=1)[:, :5]
        top1 += int((en[:, 0] == h).sum()); top3 += int((en[:, :3] == h[:, None]).any(1).sum()); top5 += int((en == h[:, None]).any(1).sum())
    n = len(onceki)
    return {"top1": top1 / n, "top3": top3 / n, "top5": top5 / n, "kayip": nll / n, "perplexity": float(np.exp(nll / n))}


def en_sik_olc(tekli, y):
    hedef = y.numpy()
    sira = np.argsort(-tekli)
    sira = sira[sira > 1]
    en = sira[:5]
    return {"top1": float((hedef == en[0]).mean()), "top3": float(np.isin(hedef, en[:3]).mean()), "top5": float(np.isin(hedef, en).mean())}


def cumle_hazirla(metin, idx, uz):
    ids = [idx.get(k, idx["<unk>"]) for k in kelimele(metin)]
    ids = ids[-(uz - 1):]
    x = np.zeros((1, uz - 1), dtype=np.int64)
    if len(ids) > 0:
        x[0, uz - 1 - len(ids):] = ids
    return torch.from_numpy(x)


@torch.no_grad()
def sonraki_kelimeler(m, metin, idx, ters, uz, k=5):
    m.eval()
    c = m(cumle_hazirla(metin, idx, uz))[0]
    c[0] = -1e9; c[1] = -1e9
    p = torch.softmax(c, 0)
    v, i = p.topk(k)
    return [(ters[int(a)], float(b)) for a, b in zip(i, v)]


@torch.no_grad()
def uret(m, metin, idx, ters, uz, adet=3, sicaklik=0.0, tohum=0):
    g = torch.Generator().manual_seed(tohum)
    m.eval()
    yazi = metin
    for _ in range(adet):
        c = m(cumle_hazirla(yazi, idx, uz))[0]
        c[0] = -1e9; c[1] = -1e9
        if sicaklik <= 0:
            s = int(c.argmax())
        else:
            s = int(torch.multinomial(torch.softmax(c / sicaklik, 0), 1, generator=g))
        yazi = yazi + " " + ters[s]
    return yazi


def kaydet(m, yol, idx, uz, **ek):
    torch.save({"state_dict": m.state_dict(), "sozluk": idx, "uzunluk": uz, **ek}, yol)


def yukle(yol, tur):
    d = torch.load(yol, map_location="cpu")
    V = len(d["sozluk"])
    m = LinkLSTM(V) if tur == "link" else BenimLSTM(V)
    m.load_state_dict(d["state_dict"])
    m.eval()
    ters = {v: k for k, v in d["sozluk"].items()}
    return m, d, ters


def uret_liste(m, metinler, idx, ters, uz, adet=3):
    """Birden çok başlangıcı tek çağrıda tamamlar (defterde döngü yazmamak için)."""
    return [uret(m, s, idx, ters, uz, adet) for s in metinler]
