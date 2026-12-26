"""Cok ajanli arastirma asistani: Planner, Search, Synthesizer. Model yerel Qwen2.5 3B ya da (anahtar varsa) Gemini."""
import os
import re
import json
import time
import urllib.parse
import urllib.request

import yerel_llm

WIKI = "https://en.wikipedia.org/w/api.php"


class YerelLLM:
    """Internetsiz, anahtarsiz yerel model (Qwen2.5 3B Instruct, GGUF)."""
    ad = "Qwen2.5 3B Instruct (yerel)"

    def uret(self, prompt, max_tokens=300):
        metin, _ = yerel_llm.sohbet([{"role": "user", "content": prompt}], max_tokens=max_tokens)
        return metin


class GeminiLLM:
    """Gemini API (google-genai kutuphanesi). GOOGLE_API_KEY gerekir. Bu calismada anahtar olmadigi icin TEST EDILMEDI."""
    def __init__(self, anahtar=None, model="gemini-2.5-flash"):
        from google import genai
        self.istemci = genai.Client(api_key=anahtar or os.environ["GOOGLE_API_KEY"])
        self.model = model
        self.ad = "Gemini (" + model + ")"

    def uret(self, prompt, max_tokens=300):
        r = self.istemci.models.generate_content(model=self.model, contents=prompt)
        return r.text.strip()


def link_plani_ayristir(yanit):
    """Linkteki ayristirma: koseli parantez, tirnak sil, virgulden bol."""
    metin = yanit.strip().replace("[", "").replace("]", "").replace('"', "")
    return [q.strip() for q in metin.split(",") if q.strip()]


def plan_ayristir(yanit, en_cok=4):
    """Benim ayristirmam: satir satir, numarayi at. Liste biciminde gelirse JSON olarak da dener."""
    yanit = yanit.strip()
    if yanit.startswith("["):
        try:
            liste = json.loads(yanit)
            return [str(x).strip() for x in liste][:en_cok]
        except ValueError:
            pass
    sorular = re.findall(r"^\s*(?:\d+[.)]|[-*])\s*(.+?\?)\s*$", yanit, flags=re.M)
    if not sorular:
        sorular = [s.strip() for s in yanit.split("\n") if s.strip().endswith("?")]
    return sorular[:en_cok]


def planner(llm, konu, link_biciminde=False):
    if link_biciminde:
        p = ("You are an expert research planner. Your task is to break down the following topic into 3-5 specific, "
             "answerable questions. Return these questions as a Python list of strings.\nTOPIC: \"" + konu + "\"\n"
             "Example output: [\"question 1\", \"question 2\", \"question 3\"]")
        ham = llm.uret(p, max_tokens=200)
        return ham, link_plani_ayristir(ham)
    p = ("You are an expert research planner. Break the topic below into exactly 3 specific, answerable questions. "
         "Write one question per line, numbered 1 to 3, each ending with a question mark. No other text.\nTOPIC: " + konu)
    ham = llm.uret(p, max_tokens=150)
    return ham, plan_ayristir(ham, 3)


def sorgu_uret(llm, soru, konu):
    p = ("Turn the question into a short Wikipedia search query of 2 to 5 words. Reply with the query only.\n"
         "Topic: " + konu + "\nQuestion: " + soru)
    return llm.uret(p, max_tokens=16).strip().strip('"').strip(".")


def _json_al(url):
    istek = urllib.request.Request(url, headers={"User-Agent": "ders-odevi-ajan/1.0"})
    with urllib.request.urlopen(istek, timeout=20) as r:
        return json.loads(r.read().decode("utf-8"))


def wiki_ara(sorgu, onbellek, max_karakter=1100):
    """Wikipedia aramasi. Sonuc onbellek sozlugune yazilir; ayni sorgu ikinci kez internet istemez."""
    if sorgu in onbellek:
        return onbellek[sorgu], True
    ara = _json_al(WIKI + "?" + urllib.parse.urlencode({"action": "query", "list": "search", "srsearch": sorgu, "format": "json", "srlimit": 1}))
    sonuc = ara["query"]["search"]
    if not sonuc:
        onbellek[sorgu] = {"baslik": "", "metin": ""}
        return onbellek[sorgu], False
    baslik = sonuc[0]["title"]
    ozet = _json_al(WIKI + "?" + urllib.parse.urlencode({"action": "query", "prop": "extracts", "exintro": 1, "explaintext": 1, "titles": baslik, "format": "json"}))
    sayfa = list(ozet["query"]["pages"].values())[0]
    onbellek[sorgu] = {"baslik": baslik, "metin": sayfa.get("extract", "")[:max_karakter]}
    return onbellek[sorgu], False


def search_agent(llm, soru, konu, onbellek):
    sorgu = sorgu_uret(llm, soru, konu)
    kayit, onbellekten = wiki_ara(sorgu, onbellek)
    return {"soru": soru, "sorgu": sorgu, "baslik": kayit["baslik"], "metin": kayit["metin"], "onbellekten": onbellekten}


def notlari_birlestir(notlar):
    parca = []
    for n in notlar:
        parca.append("### Question: " + n["soru"] + "\n### Source: Wikipedia, " + n["baslik"] + "\n" + n["metin"])
    return "\n\n---\n\n".join(parca)


def synthesizer(llm, konu, notlar=None):
    """notlar verilirse yalniz notlara dayanir. None ise model kendi bilgisiyle yazar (karsilastirma icin)."""
    if notlar is None:
        p = "Write a short report (introduction, key points, conclusion, under 200 words) on the topic: \"" + konu + "\"."
    else:
        p = ("You are an expert research analyst. Synthesize the research notes into a short report on the topic: \"" + konu + "\". "
             "Use an introduction, key findings and a conclusion, under 200 words. Use the information from the research notes ONLY. "
             "If the notes do not cover something, do not invent it.\n## Research Notes ##\n" + notlari_birlestir(notlar))
    return llm.uret(p, max_tokens=420)


def sayilar(metin):
    """Metindeki bagimsiz sayilar. Madde numaralari (1. 2.) ve harfe bitisik rakamlar (Cas9) sayilmaz."""
    metin = re.sub(r"^\s*(?:#+\s*)?\d+[.)]", " ", metin, flags=re.M)
    return set(re.findall(r"(?<![A-Za-z\d.,])\d[\d,.]*\d(?![A-Za-z])|(?<![A-Za-z\d.,])\d(?![A-Za-z\d])", metin))


def destek_orani(rapor, kaynak_metin):
    """Rapordaki sayilarin kac yuzdesi Wikipedia notlarinda da geciyor."""
    s = sayilar(rapor)
    if len(s) == 0:
        return None
    k = sayilar(kaynak_metin)
    return round(len(s & k) / len(s), 3)


def kelime_destek(rapor, kaynak_metin):
    """Rapordaki 7 harften uzun kelimelerin kac yuzdesi Wikipedia notlarinda da geciyor."""
    r = set(re.findall(r"[a-z]{7,}", rapor.lower()))
    if len(r) == 0:
        return None
    k = set(re.findall(r"[a-z]{7,}", kaynak_metin.lower()))
    return round(len(r & k) / len(r), 3)


def arastir(llm, konu, onbellek):
    """Tum akis: planner, search, synthesizer ve notsuz taban cizgisi."""
    t0 = time.time()
    ham, plan = planner(llm, konu)
    notlar = []
    for soru in plan:
        notlar.append(search_agent(llm, soru, konu, onbellek))
    rapor = synthesizer(llm, konu, notlar)
    notsuz = synthesizer(llm, konu, None)
    kaynak = notlari_birlestir(notlar)
    return {"konu": konu, "model": llm.ad, "plan_ham": ham, "plan": plan, "notlar": notlar, "rapor": rapor, "notsuz_rapor": notsuz,
            "destek_notlu": destek_orani(rapor, kaynak), "destek_notsuz": destek_orani(notsuz, kaynak),
            "kelime_notlu": kelime_destek(rapor, kaynak), "kelime_notsuz": kelime_destek(notsuz, kaynak),
            "sure_sn": round(time.time() - t0, 1)}


def link_plan_denemesi(llm, konu):
    ham, plan = planner(llm, konu, link_biciminde=True)
    return {"konu": konu, "ham": ham, "parca": plan, "ham_soru_sayisi": ham.count("?")}


def yazdir(s, rapor_uzunluk=900):
    print("Konu:", s["konu"], "| model:", s["model"], "| süre (sn):", s["sure_sn"])
    print("Planner ham yanıtı:")
    print(s["plan_ham"])
    print("Planner soruları:", len(s["plan"]))
    for n in s["notlar"]:
        print("  Soru:", n["soru"])
        print("    Arama sorgusu:", n["sorgu"], "| Wikipedia sayfası:", n["baslik"], "| not uzunluğu:", len(n["metin"]), "| önbellekten:", n["onbellekten"])
    print("--- Notlu rapor ---")
    print(s["rapor"][:rapor_uzunluk])
    print("--- Notsuz rapor ---")
    print(s["notsuz_rapor"][:rapor_uzunluk])
    print("Rapordaki sayıların notlarda geçme oranı (notlu):", s["destek_notlu"], "| (notsuz):", s["destek_notsuz"])
    print("Rapordaki uzun kelimelerin notlarda geçme oranı (notlu):", s["kelime_notlu"], "| (notsuz):", s["kelime_notsuz"])


def ozet_tablo(sonuclar):
    import pandas as pd
    satirlar = []
    for s in sonuclar:
        satirlar.append({
            "Konu": s["konu"], "Soru sayısı": len(s["plan"]), "Bulunan sayfa": sum(1 for n in s["notlar"] if n["baslik"]),
            "Not karakteri": sum(len(n["metin"]) for n in s["notlar"]),
            "Notlu rapor kelime": len(s["rapor"].split()), "Notsuz rapor kelime": len(s["notsuz_rapor"].split()),
            "Sayı sayısı notlu": len(sayilar(s["rapor"])), "Sayı sayısı notsuz": len(sayilar(s["notsuz_rapor"])),
            "Sayı desteği notlu": s["destek_notlu"], "Sayı desteği notsuz": s["destek_notsuz"],
            "Kelime desteği notlu": s["kelime_notlu"], "Kelime desteği notsuz": s["kelime_notsuz"], "Süre sn": s["sure_sn"],
        })
    return pd.DataFrame(satirlar)


def kaydet(sonuclar, yol):
    os.makedirs(os.path.dirname(yol) or ".", exist_ok=True)
    with open(yol, "w", encoding="utf-8") as f:
        json.dump(sonuclar, f, ensure_ascii=False, indent=1)


def onbellek_yukle(yol):
    if os.path.exists(yol):
        with open(yol, encoding="utf-8") as f:
            return json.load(f)
    return {}
