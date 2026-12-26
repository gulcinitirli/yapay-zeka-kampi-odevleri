"""CartPole icin DQN yardimci fonksiyonlari (notebook bu dosyayi import eder)."""
import random
import time
from collections import deque

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

torch.set_num_threads(1)
ORTAM = "CartPole-v1"


class QAgi(nn.Module):
    """4 durum girisi, iki gizli katman (128, 128), 2 eylem cikisi."""

    def __init__(self, durum=4, eylem=2, gizli=128):
        super().__init__()
        self.fc1 = nn.Linear(durum, gizli)
        self.fc2 = nn.Linear(gizli, gizli)
        self.fc3 = nn.Linear(gizli, eylem)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


def agirliklari_numpy_yap(model):
    """torch agirliklarini numpy sozlugune cevirir (Space torch kurmadan calissin diye)."""
    sd = model.state_dict()
    return {
        "W1": sd["fc1.weight"].numpy().T.copy(), "b1": sd["fc1.bias"].numpy().copy(),
        "W2": sd["fc2.weight"].numpy().T.copy(), "b2": sd["fc2.bias"].numpy().copy(),
        "W3": sd["fc3.weight"].numpy().T.copy(), "b3": sd["fc3.bias"].numpy().copy(),
    }


def numpy_ileri(w, x):
    """Torch kullanmadan ayni ag ciktisi (Q degerleri)."""
    h = np.maximum(x @ w["W1"] + w["b1"], 0.0)
    h = np.maximum(h @ w["W2"] + w["b2"], 0.0)
    return h @ w["W3"] + w["b3"]


def eylem_sec(w, durum):
    return int(np.argmax(numpy_ileri(w, np.asarray(durum, dtype=np.float32))))


def rastgele_oyna(n_episod=100, tohum=0):
    """Hic ogrenmeyen, rastgele eylem secen taban cizgisi."""
    env = gym.make(ORTAM)
    rng = np.random.default_rng(tohum)
    skorlar = []
    for i in range(n_episod):
        s, _ = env.reset(seed=int(tohum * 100000 + i))
        toplam, bitti = 0.0, False
        while not bitti:
            s, r, term, trunc, _ = env.step(int(rng.integers(0, 2)))
            toplam += r
            bitti = term or trunc
        skorlar.append(toplam)
    env.close()
    return np.array(skorlar)


def ajani_degerlendir(w, n_episod=100, tohum0=5000):
    """Acgozlu (epsilon=0) oynatir, her episodun skorunu dondurur."""
    env = gym.make(ORTAM)
    skorlar = []
    for i in range(n_episod):
        s, _ = env.reset(seed=tohum0 + i)
        toplam, bitti = 0.0, False
        while not bitti:
            s, r, term, trunc, _ = env.step(eylem_sec(w, s))
            toplam += r
            bitti = term or trunc
        skorlar.append(toplam)
    env.close()
    return np.array(skorlar)


def episod_kaydet(w, tohum=0, rastgele=False, max_adim=500):
    """Tek episodu oynatir; durumlar, eylemler ve odulleri geri verir."""
    env = gym.make(ORTAM)
    s, _ = env.reset(seed=tohum)
    rng = np.random.default_rng(tohum)
    durumlar, eylemler, oduller = [np.array(s, dtype=float)], [], []
    bitti = False
    while not bitti and len(eylemler) < max_adim:
        a = int(rng.integers(0, 2)) if rastgele else eylem_sec(w, s)
        s, r, term, trunc, _ = env.step(a)
        durumlar.append(np.array(s, dtype=float))
        eylemler.append(a)
        oduller.append(r)
        bitti = term or trunc
    env.close()
    return {"durumlar": np.array(durumlar), "eylemler": np.array(eylemler), "oduller": np.array(oduller)}


class Tampon:
    """Deneyim tamponu (replay buffer)."""

    def __init__(self, boyut, rng):
        self.d = deque(maxlen=boyut)
        self.rng = rng

    def ekle(self, s, a, r, s2, bitti):
        self.d.append((s, a, r, s2, bitti))

    def __len__(self):
        return len(self.d)

    def ornekle(self, n):
        idx = self.rng.choice(len(self.d), size=n, replace=False)
        parca = [self.d[i] for i in idx]
        s = torch.tensor(np.array([p[0] for p in parca]), dtype=torch.float32)
        a = torch.tensor([p[1] for p in parca], dtype=torch.int64).unsqueeze(1)
        r = torch.tensor([p[2] for p in parca], dtype=torch.float32).unsqueeze(1)
        s2 = torch.tensor(np.array([p[3] for p in parca]), dtype=torch.float32)
        b = torch.tensor([p[4] for p in parca], dtype=torch.float32).unsqueeze(1)
        return s, a, r, s2, b


def dqn_egit(tohum=0, surum="benim", max_episod=600, esik=None, ort_pencere=100,
             dogrulama_aralik=20, eps_azalma=0.995, eps_min=0.01, lr=5e-4,
             tampon_boyut=10000, parti=64, gamma=0.99, guncelle_her=4, tau=0.01,
             dogrulama_tohum=1000, log_her=0):
    """
    surum="link": makaledeki DQN (hedef ag yok, MSE, done = terminated veya truncated).
    surum="benim": hedef ag (yumusak guncelleme), Huber kaybi, gradyan kirpma,
                   truncated durumunu bitis saymama, dogrulamaya gore en iyi agirlik.
    esik: son ort_pencere episod ortalamasi bu degeri gecince egitim durur.
    """
    random.seed(tohum)
    np.random.seed(tohum)
    torch.manual_seed(tohum)
    rng = np.random.default_rng(tohum)
    env = gym.make(ORTAM)
    ag = QAgi()
    hedef = QAgi()
    hedef.load_state_dict(ag.state_dict())
    opt = optim.Adam(ag.parameters(), lr=lr)
    tampon = Tampon(tampon_boyut, rng)
    eps = 1.0
    t = 0
    skorlar, eps_gecmisi, dogrulama = [], [], []
    en_iyi_w, en_iyi_puan = None, -1.0
    cozuldu = None
    t0 = time.time()
    for ep in range(1, max_episod + 1):
        s, _ = env.reset(seed=tohum * 100000 + ep) if ep > 1 else env.reset(seed=tohum)
        toplam, bitti = 0.0, False
        while not bitti:
            if rng.random() > eps:
                with torch.no_grad():
                    a = int(ag(torch.tensor(s, dtype=torch.float32).unsqueeze(0)).argmax(1).item())
            else:
                a = int(rng.integers(0, 2))
            s2, r, term, trunc, _ = env.step(a)
            bitti = term or trunc
            son = bitti if surum == "link" else term
            tampon.ekle(s, a, r, s2, float(son))
            s = s2
            toplam += r
            t += 1
            if t % guncelle_her == 0 and len(tampon) >= parti:
                bs, ba, br, bs2, bb = tampon.ornekle(parti)
                if surum == "link":
                    with torch.no_grad():
                        sonraki = ag(bs2).max(1, keepdim=True)[0]
                    hedef_q = br + gamma * sonraki * (1 - bb)
                    kayip = F.mse_loss(ag(bs).gather(1, ba), hedef_q)
                else:
                    with torch.no_grad():
                        sonraki = hedef(bs2).max(1, keepdim=True)[0]
                    hedef_q = br + gamma * sonraki * (1 - bb)
                    kayip = F.smooth_l1_loss(ag(bs).gather(1, ba), hedef_q)
                opt.zero_grad()
                kayip.backward()
                if surum != "link":
                    nn.utils.clip_grad_norm_(ag.parameters(), 10.0)
                opt.step()
                if surum != "link":
                    for p, hp in zip(ag.parameters(), hedef.parameters()):
                        hp.data.copy_(tau * p.data + (1.0 - tau) * hp.data)
        eps = max(eps_min, eps * eps_azalma)
        skorlar.append(toplam)
        eps_gecmisi.append(eps)
        ort = float(np.mean(skorlar[-ort_pencere:]))
        if log_her and ep % log_her == 0:
            print("episod", ep, "ort", round(ort, 1), "eps", round(eps, 3), "sure", round(time.time() - t0))
        if surum != "link" and ep >= 100 and ep % dogrulama_aralik == 0:
            w = agirliklari_numpy_yap(ag)
            puan = float(ajani_degerlendir(w, 20, dogrulama_tohum).mean())
            dogrulama.append((ep, puan))
            if puan >= en_iyi_puan:
                en_iyi_puan, en_iyi_w = puan, w
        if esik is not None and len(skorlar) >= ort_pencere and ort >= esik and cozuldu is None:
            cozuldu = ep
            break
    env.close()
    son_w = agirliklari_numpy_yap(ag)
    return {
        "skorlar": np.array(skorlar), "eps": np.array(eps_gecmisi),
        "son_agirlik": son_w, "en_iyi_agirlik": en_iyi_w if en_iyi_w is not None else son_w,
        "dogrulama": np.array(dogrulama), "cozuldu": cozuldu,
        "sure": time.time() - t0, "adim": t, "durum_dict": ag.state_dict(),
    }


def coklu_egit(surum, tohumlar, **kw):
    """Birden fazla tohumla egitir, sonuclari bir sozlukte toplar."""
    return {t: dqn_egit(t, surum, **kw) for t in tohumlar}


def numpy_den_torch_yap(w):
    """Numpy agirliklarindan torch modeli kurar (checkpoint.pth kaydetmek icin)."""
    m = QAgi()
    sd = {
        "fc1.weight": torch.tensor(w["W1"].T.copy()), "fc1.bias": torch.tensor(w["b1"]),
        "fc2.weight": torch.tensor(w["W2"].T.copy()), "fc2.bias": torch.tensor(w["b2"]),
        "fc3.weight": torch.tensor(w["W3"].T.copy()), "fc3.bias": torch.tensor(w["b3"]),
    }
    m.load_state_dict(sd)
    return m


def ozet_tablo(sonuclar, etiket, test_tohum0=5000):
    """Her tohum icin egitim ve 100 episodluk test ozeti (ayri test tohumlariyla)."""
    import pandas as pd
    satir = []
    for t, r in sonuclar.items():
        son = ajani_degerlendir(r["son_agirlik"], 100, test_tohum0)
        iyi = ajani_degerlendir(r["en_iyi_agirlik"], 100, test_tohum0)
        dog = float(r["dogrulama"][:, 1].max()) if len(r["dogrulama"]) else np.nan
        satir.append({
            "Sürüm": etiket, "Tohum": t, "Episod": len(r["skorlar"]),
            "Çözüldüğü episod": r["cozuldu"] if r["cozuldu"] is not None else np.nan,
            "Adım": r["adim"], "Süre (sn)": round(r["sure"], 1),
            "Son ağırlık test ort": round(float(son.mean()), 1),
            "Son ağırlık test min": float(son.min()),
            "Seçilen ağırlık test ort": round(float(iyi.mean()), 1),
            "Seçilen ağırlık test min": float(iyi.min()),
            "Doğrulama en iyi": dog,
        })
    return pd.DataFrame(satir)


def egrileri_ciz(ax, sonuclar, renk, etiket, pencere=20):
    """Her tohumun hareketli ortalama ogrenme egrisini ayni eksene cizer."""
    import pandas as pd
    ilk = True
    for t, r in sonuclar.items():
        hareketli = pd.Series(r["skorlar"]).rolling(pencere, min_periods=1).mean()
        ax.plot(hareketli.values, color=renk, alpha=0.8, label=etiket if ilk else None)
        ilk = False
