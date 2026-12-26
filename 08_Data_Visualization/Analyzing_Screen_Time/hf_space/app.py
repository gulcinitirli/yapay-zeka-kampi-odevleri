from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import altair as alt
import streamlit as st

KLASOR = Path(__file__).parent
st.set_page_config(page_title="Ekran Süresi Analizi", layout="wide")


def goster(kap, grafik):
    try:
        kap.altair_chart(grafik, width="stretch")
    except TypeError:
        kap.altair_chart(grafik, use_container_width=True)


@st.cache_data
def yukle():
    return joblib.load(KLASOR / "models" / "screen_ozet.joblib")


paket = yukle()
v = paket["veri"].copy()
v = v.rename(columns={"Usage": "Kullanım (dk)", "Notif": "Bildirim", "Opened": "Açılma"})

st.title("Ekran Süresi Analizi")
st.write(
    "Bir kullanıcının Ağustos 2024 boyunca sekiz uygulamadaki günlük kullanımı (200 satır). "
    "Uygulama ve gün filtreleriyle kullanım, bildirim ve açılma ilişkisine bakabilirsiniz."
)

with st.sidebar:
    st.header("Filtreler")
    uyg = sorted(v["App"].unique())
    secili = st.multiselect("Uygulama", uyg, default=uyg)
    gunler = ["Pazartesi", "Salı", "Çarşamba", "Perşembe", "Cuma", "Cumartesi", "Pazar"]
    gsec = st.multiselect("Gün", gunler, default=gunler)

f = v[v["App"].isin(secili) & v["Gun adı"].isin(gsec)]
if f.empty:
    st.warning("Seçilen filtrelerle satır yok.")
    st.stop()

a, b, c, d = st.columns(4)
a.metric("Satır", len(f))
b.metric("Ortalama kullanım (dk)", f"{f['Kullanım (dk)'].mean():.1f}".replace(".", ","))
c.metric("Ortalama bildirim", f"{f['Bildirim'].mean():.1f}".replace(".", ","))
d.metric("Ortalama açılma", f"{f['Açılma'].mean():.1f}".replace(".", ","))

t1, t2, t3, t4 = st.tabs(["Zaman", "Uygulamalar", "İlişki", "Regresyon"])

with t1:
    g = f.groupby(["Date", "App"], as_index=False)["Kullanım (dk)"].mean()
    st.subheader("Günlük kullanım (aynı gün tekrar eden satırlar ortalandı)")
    goster(st, alt.Chart(g).mark_line(point=True).encode(x=alt.X("Date:T", title="Tarih"), y="Kullanım (dk):Q", color="App:N"))
    gt = f.groupby("Gun adı")["Kullanım (dk)"].agg(["mean", "count"]).reindex(gunler).dropna().reset_index()
    gt.columns = ["Gün", "Ortalama kullanım (dk)", "Gözlem"]
    st.subheader("Haftanın gününe göre ortalama kullanım")
    goster(st, alt.Chart(gt).mark_bar().encode(x=alt.X("Gün:N", sort=gunler), y="Ortalama kullanım (dk):Q"))
    st.dataframe(gt.round(1), hide_index=True, width="stretch")
    st.caption("Gün hücrelerinde gözlem sayısı küçüktür, uygulama bazında bazı günlerde yalnız 1 ile 8 satır vardır.")

with t2:
    o = paket["uygulama"].loc[[x for x in paket["uygulama"].index if x in secili]].reset_index()
    o.columns = ["Uygulama", "Ortalama kullanım", "Ortalama bildirim", "Ortalama açılma", "Kullanım std", "Satır"]
    st.subheader("Uygulama başına ortalama kullanım (dk)")
    goster(st, alt.Chart(o).mark_bar().encode(x=alt.X("Uygulama:N", sort="-y"), y="Ortalama kullanım:Q", color="Uygulama:N"))
    st.dataframe(o, hide_index=True, width="stretch")

with t3:
    x = st.selectbox("Yatay eksen", ["Bildirim", "Açılma"])
    st.subheader("Kullanım ile " + x.lower())
    goster(st, alt.Chart(f).mark_circle(size=70, opacity=0.7).encode(x=x + ":Q", y="Kullanım (dk):Q", color="App:N", tooltip=["App", "Date", x, "Kullanım (dk)"]))
    if len(f) > 3:
        st.write("Seçili satırlarda korelasyon: " + f"{f[x].corr(f['Kullanım (dk)']):.2f}".replace(".", ","))
    st.caption("Bütün veride görünen ilişki büyük ölçüde uygulamalar arası farktan gelir. Tek uygulama seçince ilişki zayıflar.")

with t4:
    r = paket["r_kare"]
    st.subheader("Kullanım süresini ne açıklıyor? (R kare)")
    rt = pd.DataFrame({"Model": ["Yalnız açılma ve bildirim", "Yalnız uygulama adı", "Hepsi birlikte"], "R kare": [r["sadece_acilma_bildirim"], r["sadece_uygulama"], r["hepsi"]]})
    goster(st, alt.Chart(rt).mark_bar().encode(x=alt.X("Model:N", sort=None), y=alt.Y("R kare:Q", scale=alt.Scale(domain=[0, 1]))))
    st.dataframe(rt.round(3), hide_index=True, width="stretch")
    st.write("Regresyon katsayıları (referans uygulama 8 Ball Pool)")
    st.dataframe(paket["katsayi"], width="stretch")

st.caption("Çalışma Zafer Acar'ın Yapay Zeka Kampı ödevi kapsamındadır. Hazırlayan: Dr. Gülçin Itırlı Aslan")
