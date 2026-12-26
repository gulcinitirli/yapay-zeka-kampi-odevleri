import json
from pathlib import Path

import pandas as pd
import altair as alt
import streamlit as st

KLASOR = Path(__file__).parent
st.set_page_config(page_title="CrewAI Ajan Ekibi", layout="wide")

EKIPLER = {
    "link_aynen": "Linkteki ekip (aynen)",
    "link_zincirli": "Linkteki ekip (context=[task1])",
    "link_zincirsiz": "Linkteki ekip (context boş)",
    "benim": "Benim üç ajanlı ekibim",
}


def goster(kap, grafik):
    try:
        kap.altair_chart(grafik, width="stretch")
    except TypeError:
        kap.altair_chart(grafik, use_container_width=True)


@st.cache_data
def yukle():
    with open(KLASOR / "models" / "crew_calismalari.json", encoding="utf-8") as f:
        return json.load(f)


veri = yukle()
konular = [r["konu"] for r in veri]

st.title("CrewAI ile ajan ekibi: pazar araştırması ve içerik stratejisi")
st.write(
    "Bu uygulama yeni bir model çalıştırmıyor. Notebook'ta yerel Qwen2.5 3B Instruct modeliyle üretilmiş gerçek ekip çıktılarını gösteriyor, "
    "çünkü model 2 GB ve Space'e konmuyor. Ajan çıktıları İngilizce, arayüz Türkçe. Çıktıdaki şirket adlarını modelin kendi bilgisinden yazdığını unutmayın, doğrulanmadı."
)

konu = st.selectbox("Konu", konular)
r = veri[konular.index(konu)]
o = r["olcu"]

st.subheader("Bağlam aktarımı ölçümü")
c = st.columns(4)
c[0].metric("Linkteki ekip (aynen)", str(o["link_aynen"]).replace(".", ","))
c[1].metric("Linkteki ekip, context boş", str(o["link_zincirsiz"]).replace(".", ","))
c[2].metric("Benim 1. ve 2. görev", str(o["benim_1_2"]).replace(".", ","))
c[3].metric("Benim 2. ve 3. görev", str(o["benim_2_3"]).replace(".", ","))
st.caption(
    "Ölçüt: birinci görevin çıktısındaki ayırt edici kelimelerin ikinci çıktıda geçen oranı. Kelime ortaklığı ölçüyor, anlamı ölçmüyor. "
    "Aynen ve zincirli ekip aynı prompt mu: " + ("evet" if o["aynen_ile_zincirli_ayni_prompt"] else "hayır")
    + ". Aynı çıktıyı verdi mi: " + ("evet" if o["aynen_ile_zincirli_ayni_cikti"] else "hayır") + "."
)

tablo = pd.DataFrame({"Ekip": [EKIPLER["link_aynen"], EKIPLER["link_zincirli"], EKIPLER["link_zincirsiz"], "Benim 1 ve 2", "Benim 2 ve 3"],
                      "Ortak kelime oranı": [o["link_aynen"], o["link_zincirli"], o["link_zincirsiz"], o["benim_1_2"], o["benim_2_3"]]})
g = alt.Chart(tablo).mark_bar().encode(x=alt.X("Ekip:N", sort=None), y=alt.Y("Ortak kelime oranı:Q", scale=alt.Scale(domain=[0, 1.05])), tooltip=["Ekip", "Ortak kelime oranı"])
goster(st, g.properties(height=300))

st.subheader("Ekip çıktıları")
ek = st.radio("Ekip", list(EKIPLER.keys()), format_func=lambda k: EKIPLER[k], horizontal=True)
x = r[ek]
m = st.columns(4)
m[0].metric("Model çağrısı", x["cagri"])
m[1].metric("Önbellekten", x["onbellek"])
m[2].metric("Üretilen token", x["token"])
m[3].metric("Süre (sn)", str(x["sure_sn"]).replace(".", ","))
for i, cikti in enumerate(x["ciktilar"]):
    with st.expander("Görev " + str(i + 1) + ": " + x["roller"][i], expanded=(i == len(x["ciktilar"]) - 1)):
        st.caption(x["gorevler"][i])
        st.text(cikti)

st.subheader("Bütün çalışmaların özeti")
satir = []
for rr in veri:
    for a in EKIPLER:
        xx = rr[a]
        satir.append({"Konu": rr["konu"], "Ekip": EKIPLER[a], "Görev": len(xx["ciktilar"]), "Model çağrısı": xx["cagri"],
                      "Önbellekten": xx["onbellek"], "Token": xx["token"], "Süre (sn)": xx["sure_sn"]})
st.dataframe(pd.DataFrame(satir), hide_index=True)
