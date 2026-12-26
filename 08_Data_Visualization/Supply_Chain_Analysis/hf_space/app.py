from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import altair as alt
import streamlit as st

KLASOR = Path(__file__).parent
st.set_page_config(page_title="Tedarik Zinciri Analizi", layout="wide")


def goster(kap, grafik):
    try:
        kap.altair_chart(grafik, width="stretch")
    except TypeError:
        kap.altair_chart(grafik, use_container_width=True)


@st.cache_data
def yukle():
    return joblib.load(KLASOR / "models" / "supply_ozet.joblib")


paket = yukle()
v = paket["veri"].copy()

st.title("Tedarik Zinciri Analizi")
st.write(
    "Güzellik ve kişisel bakım girişiminin 100 ürünlük tedarik zinciri verisi. Grafiklerde toplam ile ortalamayı yan yana "
    "göstermek için bir seçim kutusu var, çünkü grup toplamı çoğu zaman sadece sipariş sayısını yansıtır."
)

with st.sidebar:
    st.header("Filtreler")
    tip = st.multiselect("Ürün tipi", sorted(v["Product type"].unique()), default=sorted(v["Product type"].unique()))
    kar = st.multiselect("Kargo firması", sorted(v["Shipping carriers"].unique()), default=sorted(v["Shipping carriers"].unique()))
    mod = st.multiselect("Taşıma modu", sorted(v["Transportation modes"].unique()), default=sorted(v["Transportation modes"].unique()))

f = v[v["Product type"].isin(tip) & v["Shipping carriers"].isin(kar) & v["Transportation modes"].isin(mod)]
if f.empty:
    st.warning("Seçilen filtrelerle satır yok.")
    st.stop()

a, b, c, d = st.columns(4)
a.metric("Ürün (SKU)", len(f))
b.metric("Toplam gelir", f"{f['Revenue generated'].sum():,.0f}".replace(",", "."))
c.metric("Ortalama kusur oranı", f"{f['Defect rates'].mean():.2f}".replace(".", ","))
d.metric("Ortalama maliyet", f"{f['Costs'].mean():.1f}".replace(".", ","))

olcu = st.radio("Özet ölçüsü", ["Toplam", "Ortalama", "Sipariş sayısı"], horizontal=True)
fn = {"Toplam": "sum", "Ortalama": "mean", "Sipariş sayısı": "count"}[olcu]

t1, t2, t3, t4, t5 = st.tabs(["Fiyat ve gelir", "Kargo", "Taşıma modu", "Kusur", "Testler"])


def grup(sutun, deger):
    g = f.groupby(sutun)[deger].agg(fn).reset_index()
    g.columns = [sutun, olcu]
    return g


with t1:
    st.subheader("Fiyat ile gelir (ürün tipine göre doğrusal çizgi)")
    nokta = alt.Chart(f).mark_circle(size=60, opacity=0.7).encode(x="Price:Q", y="Revenue generated:Q", color="Product type:N", tooltip=["SKU", "Price", "Revenue generated"])
    cizgi = nokta.transform_regression("Price", "Revenue generated", groupby=["Product type"]).mark_line()
    goster(st, nokta + cizgi)
    st.dataframe(paket["fiyat_gelir"], width="stretch")
    st.caption("Her ürün tipinde korelasyonun p değeri 0,05'ten büyüktür, yani fiyat ile gelir arasında anlamlı bir ilişki yoktur.")

with t2:
    x, y = st.columns(2)
    x.subheader("Kargo firmasına göre gelir")
    goster(x, alt.Chart(grup("Shipping carriers", "Revenue generated")).mark_bar().encode(x="Shipping carriers:N", y=olcu + ":Q", color="Shipping carriers:N"))
    y.subheader("Kargo firmasına göre kargo maliyeti")
    goster(y, alt.Chart(grup("Shipping carriers", "Shipping costs")).mark_bar(color="darkorange").encode(x="Shipping carriers:N", y=olcu + ":Q"))
    st.dataframe(paket["kargo"], width="stretch")
    st.caption("Toplam seçildiğinde B firması önde görünür, çünkü en çok siparişi o taşır. Ortalamaya geçince fark kapanır.")

with t3:
    x, y = st.columns(2)
    x.subheader("Taşıma moduna göre maliyet")
    goster(x, alt.Chart(grup("Transportation modes", "Costs")).mark_bar().encode(x="Transportation modes:N", y=olcu + ":Q", color="Transportation modes:N"))
    y.subheader("Taşıma moduna göre kusur oranı")
    kg = f.groupby("Transportation modes")["Defect rates"].mean().reset_index()
    goster(y, alt.Chart(kg).mark_bar(color="seagreen").encode(x="Transportation modes:N", y="Defect rates:Q"))
    st.dataframe(paket["mod"], width="stretch")

with t4:
    st.subheader("Kusur oranı dağılımı")
    sec = st.selectbox("Gruplama", ["Product type", "Transportation modes", "Supplier name", "Inspection results"])
    goster(st, alt.Chart(f).mark_boxplot().encode(x=sec + ":N", y="Defect rates:Q", color=sec + ":N"))
    st.dataframe(f.groupby(sec)["Defect rates"].agg(["count", "mean", "median"]).round(2), width="stretch")

with t5:
    st.subheader("Grup farkı testleri")
    st.dataframe(paket["testler"], hide_index=True, width="stretch")
    st.write("Hiçbir test 0,05'in altında değildir, yani kargo, taşıma modu, ürün tipi ve tedarikçi arasındaki farklar gürültüden ayırt edilemez.")
    st.dataframe(paket["konum"], width="stretch")

st.caption("Çalışma Zafer Acar'ın Yapay Zeka Kampı ödevi kapsamındadır. Hazırlayan: Dr. Gülçin Itırlı Aslan")
