from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import altair as alt
import streamlit as st

KLASOR = Path(__file__).parent
st.set_page_config(page_title="Netflix İçerik Stratejisi", layout="wide")


def goster(kap, grafik):
    try:
        kap.altair_chart(grafik, width="stretch")
    except TypeError:
        kap.altair_chart(grafik, use_container_width=True)


@st.cache_data
def yukle():
    return joblib.load(KLASOR / "models" / "netflix_ozet.joblib")


paket = yukle()
v, tekil = paket["veri"].copy(), paket["tekil"].copy()
v["Dil"] = v["Language"].astype(str)
v["Tür"] = v["Type"].astype(str).map({"Show": "Dizi", "Movie": "Film"})
v["Dönem"] = v["Donem"].astype(str)

st.title("Netflix İçerik Stratejisi Analizi")
st.write(
    "Netflix'in 2023 izlenme saati raporundaki iki altı aylık liste (24.812 satır) üzerinde tür, dil, yayın günü ve mevsim "
    "karşılaştırmaları. Soldaki filtreler bütün grafikleri değiştirir."
)

with st.sidebar:
    st.header("Filtreler")
    tur = st.multiselect("Tür", ["Dizi", "Film"], default=["Dizi", "Film"])
    diller = sorted(v["Dil"].unique())
    dil = st.multiselect("Dil", diller, default=diller)
    donem = st.radio("Dönem", ["Hepsi"] + sorted(v["Dönem"].unique()))

f = v[v["Tür"].isin(tur) & v["Dil"].isin(dil)]
if donem != "Hepsi":
    f = f[f["Dönem"] == donem]

if f.empty:
    st.warning("Seçilen filtrelerle satır yok.")
    st.stop()

k1, k2, k3, k4 = st.columns(4)
k1.metric("Satır sayısı", f"{len(f):,}".replace(",", "."))
k2.metric("Toplam izlenme (milyar saat)", f"{f['Hours'].sum() / 1e9:.1f}".replace(".", ","))
k3.metric("Ortanca izlenme (milyon saat)", f"{f['Hours'].median() / 1e6:.1f}".replace(".", ","))
k4.metric("Tekil başlık", f"{f['Title'].nunique():,}".replace(",", "."))

t1, t2, t3, t4 = st.tabs(["Tür ve dil", "Yayın günü", "Mevsim", "Tablo"])

with t1:
    a, b = st.columns(2)
    g = f.groupby("Tür", observed=True)["Hours"].sum().div(1e9).reset_index()
    a.subheader("Türe göre toplam izlenme (milyar saat)")
    goster(a, alt.Chart(g).mark_bar().encode(x="Tür:N", y=alt.Y("Hours:Q", title="Milyar saat"), color="Tür:N"))
    d = f.groupby("Dil", observed=True)["Hours"].agg(["sum", "median", "count"]).reset_index()
    d["Toplam (milyar saat)"] = d["sum"] / 1e9
    b.subheader("Dile göre toplam izlenme (milyar saat)")
    goster(b, alt.Chart(d).mark_bar().encode(x=alt.X("Dil:N", sort="-y"), y="Toplam (milyar saat):Q", color="Dil:N"))
    d["Ortanca (milyon saat)"] = (d["median"] / 1e6).round(2)
    d["Satır"] = d["count"]
    st.dataframe(d[["Dil", "Toplam (milyar saat)", "Ortanca (milyon saat)", "Satır"]].round(2), hide_index=True, width="stretch")
    st.caption("Toplam ile ortanca farklı hikâye anlatır: çok sayıda başlığı olan dil toplamda öne çıkar.")

with t2:
    r = f.dropna(subset=["Release"]).copy()
    gun_adlari = {0: "Pazartesi", 1: "Salı", 2: "Çarşamba", 3: "Perşembe", 4: "Cuma", 5: "Cumartesi", 6: "Pazar"}
    r["Gün"] = r["Release"].dt.dayofweek.map(gun_adlari)
    gt = r.groupby("Gün")["Hours"].agg(["count", "median"]).reindex(list(gun_adlari.values())).reset_index()
    gt["Ortanca (milyon saat)"] = gt["median"] / 1e6
    gt["Pay (yüzde)"] = gt["count"] / gt["count"].sum() * 100
    x, y = st.columns(2)
    x.subheader("Yayın sayısı (yüzde)")
    goster(x, alt.Chart(gt).mark_bar().encode(x=alt.X("Gün:N", sort=list(gun_adlari.values())), y="Pay (yüzde):Q"))
    y.subheader("Ortanca izlenme (milyon saat)")
    goster(y, alt.Chart(gt).mark_bar(color="darkorange").encode(x=alt.X("Gün:N", sort=list(gun_adlari.values())), y="Ortanca (milyon saat):Q"))
    st.caption("Yayın tarihi bilinen " + str(len(r)) + " satır kullanıldı. Cuma günü çok sayıda yayın yapıldığı için payı yüksektir, bu bir hacim etkisidir.")

with t3:
    r = f.dropna(subset=["Release"]).copy()
    mevsim = {12: "Kış", 1: "Kış", 2: "Kış", 3: "Bahar", 4: "Bahar", 5: "Bahar", 6: "Yaz", 7: "Yaz", 8: "Yaz", 9: "Sonbahar", 10: "Sonbahar", 11: "Sonbahar"}
    r["Mevsim"] = r["Release"].dt.month.map(mevsim)
    m = r.groupby("Mevsim")["Hours"].agg(["sum", "count"]).reindex(["Kış", "Bahar", "Yaz", "Sonbahar"]).reset_index()
    m["Toplam (milyar saat)"] = m["sum"] / 1e9
    st.subheader("Yayın mevsimine göre toplam izlenme (milyar saat)")
    goster(st, alt.Chart(m).mark_bar().encode(x=alt.X("Mevsim:N", sort=["Kış", "Bahar", "Yaz", "Sonbahar"]), y="Toplam (milyar saat):Q", color="Mevsim:N"))
    st.dataframe(m[["Mevsim", "Toplam (milyar saat)", "count"]].rename(columns={"count": "Satır"}).round(2), hide_index=True, width="stretch")
    st.caption("Mevsimler arasındaki fark küçüktür ve yayın tarihi eski başlıkların tamamında bilinmez.")

with t4:
    st.subheader("En çok izlenen 200 satır")
    s = f.sort_values("Hours", ascending=False).head(200)[["Title", "Tür", "Dil", "Dönem", "Hours", "Release"]]
    st.dataframe(s, hide_index=True, width="stretch")

st.caption("Çalışma Zafer Acar'ın Yapay Zeka Kampı ödevi kapsamındadır. Hazırlayan: Dr. Gülçin Itırlı Aslan")
