import json
import os
from pathlib import Path

import pandas as pd
import altair as alt
import streamlit as st

KLASOR = Path(__file__).parent
st.set_page_config(page_title="Çok Ajanlı Araştırma Asistanı", layout="wide")


def goster(kap, grafik):
    try:
        kap.altair_chart(grafik, width="stretch")
    except TypeError:
        kap.altair_chart(grafik, use_container_width=True)


@st.cache_data
def yukle():
    with open(KLASOR / "models" / "gemini_calismalari.json", encoding="utf-8") as f:
        return json.load(f)


def virgulle_bol(yanit):
    """Linkteki ayrıştırma: köşeli parantez ve tırnakları sil, virgülden böl."""
    metin = yanit.strip().replace("[", "").replace("]", "").replace('"', "")
    return [q.strip() for q in metin.split(",") if q.strip()]


veri = yukle()
calismalar = veri["calismalar"]
konular = [c["konu"] for c in calismalar]

st.title("Planner, Search ve Synthesizer ajanları")
st.write(
    "Linkteki makale üç ajanı Gemini API ile kuruyor. Benim çalışmamda aynı üç ajan yerel Qwen2.5 3B Instruct modeliyle ve Wikipedia aramasıyla çalıştı. "
    "Aşağıdaki sonuçlar notebook'ta üretilmiş gerçek çıktılar, model Space'e konmuyor. Çıktılar İngilizce, arayüz Türkçe."
)

sek1, sek2, sek3 = st.tabs(["Kayıtlı araştırmalar", "Linkteki virgül sorunu", "Kendi anahtarınla çalıştır"])

with sek1:
    konu = st.selectbox("Konu", konular)
    c = calismalar[konular.index(konu)]
    m = st.columns(4)
    m[0].metric("Planner sorusu", len(c["plan"]))
    m[1].metric("Bulunan Wikipedia sayfası", sum(1 for n in c["notlar"] if n["baslik"]))
    m[2].metric("Kelime desteği (notlu rapor)", str(round(c["kelime_notlu"], 3)).replace(".", ","))
    m[3].metric("Süre (sn)", str(c["sure_sn"]).replace(".", ","))
    st.subheader("1. Planner")
    st.text(c["plan_ham"])
    st.subheader("2. Search")
    for n in c["notlar"]:
        with st.expander(n["soru"]):
            st.write("Arama sorgusu: " + n["sorgu"] + " | Wikipedia sayfası: " + n["baslik"])
            st.text(n["metin"])
    st.subheader("3. Synthesizer")
    a, b = st.columns(2)
    a.markdown("**Notlara dayanan rapor**")
    a.text(c["rapor"])
    b.markdown("**Notsuz rapor (model kendi bilgisiyle yazdı)**")
    b.text(c["notsuz_rapor"])
    st.caption("Kelime desteği, rapordaki en az yedi harfli kelimelerin notlarda geçme oranıdır. Kelime ve sayı ortaklığını ölçer, cümlelerin doğruluğunu ölçmez.")
    tablo = pd.DataFrame({"Konu": konular * 2,
                          "Rapor": ["Notlu"] * len(konular) + ["Notsuz"] * len(konular),
                          "Oran": [x["kelime_notlu"] for x in calismalar] + [x["kelime_notsuz"] for x in calismalar]})
    g = alt.Chart(tablo).mark_bar().encode(x=alt.X("Konu:N", sort=None), y=alt.Y("Oran:Q", scale=alt.Scale(domain=[0, 1.05])), color="Rapor:N", xOffset="Rapor:N", tooltip=["Konu", "Rapor", "Oran"])
    goster(st, g.properties(height=300))

with sek2:
    st.write("Linkteki Planner cevabı Python listesi olarak ister ve virgülden böler. Soruların içinde virgül varsa soru parçalanır. Kutudaki cevabı değiştirip dene.")
    ornek = veri["link_virgul_ornegi"]["yanit"]
    yanit = st.text_area("Modelin cevabı", ornek, height=120)
    parcalar = virgulle_bol(yanit)
    st.write("Linkteki ayrıştırmadan çıkan parça sayısı: " + str(len(parcalar)) + " | cevapta geçen soru işareti: " + str(yanit.count("?")))
    st.dataframe(pd.DataFrame({"Parça": parcalar}), hide_index=True)
    st.subheader("Gerçek model cevapları")
    for d in veri["link_planner"]:
        with st.expander(d["konu"]):
            st.text(d["ham"])
            st.write("Soru işareti: " + str(d["ham_soru_sayisi"]) + " | parça: " + str(len(d["parca"])))

with sek3:
    st.write(
        "Gemini anahtarın varsa aynı akışı kendi konunda çalıştırabilirsin. Bu bölümü anahtar olmadığı için ben deneyemedim, "
        "kod `google-genai` kütüphanesine ve `gemini-2.5-flash` modeline göre yazıldı. Anahtar kaydedilmez, yalnız bu oturumda kullanılır."
    )
    anahtar = st.text_input("Gemini API anahtarı", type="password")
    kullanici_konu = st.text_input("Konu", "Graphene batteries")
    calis = st.button("Çalıştır")
    if calis and not anahtar:
        st.warning("Önce bir anahtar gir.")
    elif calis:
        try:
            from google import genai
            istemci = genai.Client(api_key=anahtar)
            cevap = istemci.models.generate_content(
                model="gemini-2.5-flash",
                contents="Break the topic into exactly 3 specific questions, one per line, then answer each in two sentences. Topic: " + kullanici_konu)
            st.text(cevap.text)
        except Exception as e:
            st.error("Çağrı başarısız: " + type(e).__name__ + ". Anahtarı ve kütüphane kurulumunu kontrol et.")
