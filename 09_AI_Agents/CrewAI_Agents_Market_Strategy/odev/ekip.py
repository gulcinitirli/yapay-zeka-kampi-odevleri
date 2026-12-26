"""CrewAI ekipleri: yerel model ile calisan ajanlar, gorevler, calistirma ve olcutler."""
import os
import re
import time
import json
import hashlib
import logging

os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")
os.environ.setdefault("OTEL_SDK_DISABLED", "true")
os.environ.setdefault("CREWAI_TRACING_ENABLED", "false")

logging.disable(logging.WARNING)
from crewai import Agent, Task, Crew, BaseLLM, Process
import yerel_llm


class YerelCrewLLM(BaseLLM):
    """CrewAI'nin BaseLLM sinifindan turetilmis yerel model sarmalayicisi (linkteki LocalLLMWrapper yerine)."""

    def __init__(self, max_tokens=450):
        super().__init__(model="qwen2.5-3b-instruct-q4_k_m", temperature=0.0)
        self.cagri = 0
        self.token = 0
        self.onbellek_vurus = 0
        self.max_tokens = max_tokens
        self.onbellek = {}
        self.izler = []

    def call(self, messages, tools=None, callbacks=None, available_functions=None,
             from_task=None, from_agent=None, **kw):
        if isinstance(messages, str):
            messages = [{"role": "user", "content": messages}]
        anahtar = hashlib.md5(json.dumps(messages, ensure_ascii=False).encode("utf-8")).hexdigest()[:10]
        self.izler.append(anahtar)
        if anahtar in self.onbellek:
            self.onbellek_vurus += 1
            return self.onbellek[anahtar]
        self.cagri += 1
        metin, tok = yerel_llm.sohbet(messages, max_tokens=self.max_tokens)
        self.token += tok
        self.onbellek[anahtar] = metin
        return metin

    def supports_function_calling(self):
        return False

    def supports_stop_words(self):
        return False

    def get_context_window_size(self):
        return 4096


def ajan(rol, hedef, gecmis, llm):
    return Agent(role=rol, goal=hedef, backstory=gecmis, llm=llm, verbose=False, allow_delegation=False)


def link_ekibi(konu, llm, mod="aynen"):
    """Linkteki iki ajanli akis. mod: "aynen" (context verilmez, linkteki gibi), "zincirli" (context=[t1]), "zincirsiz" (context=[])."""
    a1 = ajan("Market Research Analyst", "Analyze competitors and summarize their marketing strategies in the " + konu,
              "You are an experienced analyst who studies markets and finds opportunities.", llm)
    a2 = ajan("Content Strategist", "Use research to create a compelling marketing strategy document for the " + konu,
              "You are a creative strategist who writes clear content plans.", llm)
    t1 = Task(description="List top 3 competitors in the " + konu + " and their marketing strategies based on current trends. Keep it under 150 words.",
              expected_output="A short list of 3 competitors with their strategies.", agent=a1)
    d2 = "Create a content marketing strategy for a new brand in the " + konu + " based on the competitor summary. Keep it under 150 words."
    e2 = "A short content marketing strategy."
    if mod == "zincirli":
        t2 = Task(description=d2, expected_output=e2, agent=a2, context=[t1])
    elif mod == "zincirsiz":
        t2 = Task(description=d2, expected_output=e2, agent=a2, context=[])
    else:
        t2 = Task(description=d2, expected_output=e2, agent=a2)
    return Crew(agents=[a1, a2], tasks=[t1, t2], process=Process.sequential, verbose=False), [t1, t2]


def benim_ekibim(konu, llm):
    """Benim surum: uc ajan (analist, strateji, editor). Her gorev oncekilerin ciktisini baglam olarak alir."""
    a1 = ajan("Market Research Analyst", "Find the top 3 competitors in the " + konu + " and the marketing channel each one uses",
              "You are a careful analyst. You only state what you can support and you name concrete companies.", llm)
    a2 = ajan("Content Strategist", "Turn the competitor findings into a content plan for a new brand in the " + konu,
              "You are a strategist who always builds the plan on the exact competitors and channels in the research.", llm)
    a3 = ajan("Critical Editor", "Find the two weakest points of the plan and rewrite the plan so it fixes them",
              "You are a strict editor who checks the plan against the research and removes vague advice.", llm)
    t1 = Task(description="Find the top 3 competitors in the " + konu + ". For each one give one marketing channel and one tactic. Keep it under 120 words.",
              expected_output="Three competitors, each with one channel and one tactic.", agent=a1)
    t2 = Task(description="Write a content plan for a new brand in the " + konu + " that answers each competitor named in the research. Keep it under 120 words.",
              expected_output="A content plan with three actions, each tied to a named competitor.", agent=a2, context=[t1])
    t3 = Task(description="Review the content plan against the research. Name two weak points, then give a short improved plan. Keep it under 150 words.",
              expected_output="Two weak points and an improved plan.", agent=a3, context=[t1, t2])
    return Crew(agents=[a1, a2, a3], tasks=[t1, t2, t3], process=Process.sequential, verbose=False), [t1, t2, t3]


def kelimeler(metin, en_az=6):
    return set(re.findall(r"[a-zA-Z]{%d,}" % en_az, metin.lower()))


def ortusme(birinci, ikinci, gorev_metni=""):
    """Birinci gorevin ayirt edici kelimelerinin (>=6 harf, gorev metninde olmayanlar) ikinci ciktida gecme orani."""
    k1 = kelimeler(birinci) - kelimeler(gorev_metni)
    if len(k1) == 0:
        return 0.0
    k2 = kelimeler(ikinci)
    return round(len(k1 & k2) / len(k1), 3)


def _ayri_is_parcasinda(fonk):
    """Jupyter cekirdeginde calisan olay dongusu kickoff'u engeller; ayri is parcasinda calistirip bekler."""
    import threading
    hata = []

    def is_():
        try:
            fonk()
        except BaseException as e:
            hata.append(e)

    t = threading.Thread(target=is_)
    t.start()
    t.join()
    if hata:
        raise hata[0]


def calistir(ad, kur, konu, llm):
    ekip, gorevler = kur(konu)
    c0, k0, t0, v0, i0 = llm.cagri, llm.token, time.time(), llm.onbellek_vurus, len(llm.izler)
    _ayri_is_parcasinda(ekip.kickoff)
    sonuc = {
        "ad": ad, "konu": konu, "sure_sn": round(time.time() - t0, 1), "cagri": llm.cagri - c0, "onbellek": llm.onbellek_vurus - v0, "promptlar": llm.izler[i0:], "token": llm.token - k0,
        "ciktilar": [g.output.raw for g in gorevler], "gorevler": [g.description for g in gorevler],
        "roller": [g.agent.role for g in gorevler],
    }
    return sonuc


def kaydet(sonuclar, yol):
    os.makedirs(os.path.dirname(yol) or ".", exist_ok=True)
    with open(yol, "w", encoding="utf-8") as f:
        json.dump(sonuclar, f, ensure_ascii=False, indent=1)


def konu_calis(konu, llm):
    """Bir konu icin dort ekip calistirir ve ortusme olcutlerini hesaplar."""
    aynen = calistir("link_aynen", lambda k: link_ekibi(k, llm, "aynen"), konu, llm)
    zincirli = calistir("link_zincirli", lambda k: link_ekibi(k, llm, "zincirli"), konu, llm)
    zincirsiz = calistir("link_zincirsiz", lambda k: link_ekibi(k, llm, "zincirsiz"), konu, llm)
    benim = calistir("benim_uc_ajan", lambda k: benim_ekibim(k, llm), konu, llm)
    a, z, s, b = aynen["ciktilar"], zincirli["ciktilar"], zincirsiz["ciktilar"], benim["ciktilar"]
    olcu = {
        "link_aynen": ortusme(a[0], a[1], aynen["gorevler"][1]),
        "link_zincirli": ortusme(z[0], z[1], zincirli["gorevler"][1]),
        "link_zincirsiz": ortusme(s[0], s[1], zincirsiz["gorevler"][1]),
        "benim_1_2": ortusme(b[0], b[1], benim["gorevler"][1]),
        "benim_2_3": ortusme(b[1], b[2], benim["gorevler"][2]),
        "benim_1_3": ortusme(b[0], b[2], benim["gorevler"][2]),
        "aynen_ile_zincirli_ayni_prompt": aynen["promptlar"] == zincirli["promptlar"],
        "aynen_ile_zincirli_ayni_cikti": a == z,
        "zincirsiz_ikinci_prompt_farkli": zincirsiz["promptlar"][1] != zincirli["promptlar"][1],
    }
    return {"konu": konu, "link_aynen": aynen, "link_zincirli": zincirli, "link_zincirsiz": zincirsiz, "benim": benim, "olcu": olcu}


def ozet_tablo(sonuclar):
    import pandas as pd
    satir = []
    for r in sonuclar:
        for ad in ("link_aynen", "link_zincirli", "link_zincirsiz", "benim"):
            x = r[ad]
            satir.append({"Konu": r["konu"], "Ekip": x["ad"], "Görev sayısı": len(x["ciktilar"]), "Model çağrısı": x["cagri"],
                          "Önbellekten": x["onbellek"], "Üretilen token": x["token"], "Süre (sn)": x["sure_sn"]})
    return pd.DataFrame(satir)


def yazdir(r, ekipler=("link_zincirli", "link_zincirsiz", "benim")):
    """Secilen ekiplerin gorev ciktilarini sirayla yazdirir."""
    for ad in ekipler:
        x = r[ad]
        print("=" * 70)
        print("EKİP:", x["ad"], "| konu:", x["konu"], "| model çağrısı:", x["cagri"], "| önbellekten:", x["onbellek"], "| süre:", x["sure_sn"], "sn")
        for i, cikti in enumerate(x["ciktilar"]):
            print("-" * 70)
            print("GÖREV", i + 1, "(" + x["roller"][i] + ")")
            print(cikti)
