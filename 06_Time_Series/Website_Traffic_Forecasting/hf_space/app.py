from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

KLASOR = Path(__file__).parent
TUR = 'gun'
st.set_page_config(page_title='Web Sitesi Ziyaret Tahmini', layout="centered")


@st.cache_resource
def model_yukle(dosya):
    return joblib.load(KLASOR / "models" / dosya)


@st.cache_data
def gecmis_yukle(tur, carpan):
    if tur == "hisse":
        df = pd.read_csv(KLASOR / 'website_traffic.csv', parse_dates=["Date"])
        return (df.set_index("Date")["Close"] * carpan).rename("Geçmiş")
    if tur == "gun":
        df = pd.read_csv(KLASOR / 'website_traffic.csv')
        df["Date"] = pd.to_datetime(df["Date"], format="%d/%m/%Y")
        return df.set_index("Date")["Views"].rename("Geçmiş")
    df = pd.read_csv(KLASOR / 'website_traffic.csv')
    df["Time Period"] = pd.to_datetime(df["Time Period"], format="%d/%m/%Y")
    return (df.set_index("Time Period")["Subscribers"] / 1e6).rename("Geçmiş")


def sayi(x):
    return f"{x:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")


def tarihler(son, adet):
    son = pd.Timestamp(son)
    if TUR == "hisse":
        return pd.bdate_range(son + pd.Timedelta(days=1), periods=adet)
    if TUR == "gun":
        return pd.date_range(son + pd.Timedelta(days=1), periods=adet, freq="D")
    return pd.date_range(son, periods=adet + 1, freq="QS")[1:]


st.title('Web Sitesi Ziyaret Tahmini')
st.write("Zafer Acar'ın Yapay Zeka Kampı ödevi. Modelin nasıl kurulduğu Website_Traffic_Forecasting.ipynb defterinde adım adım anlatılıyor.")
st.write('Bir web sitesinin günlük ziyaret sayısını önümüzdeki günler için tahmin eder. Veri: 391 gün (1 Haziran 2021 ile 26 Haziran 2022). Veride haftalık bir döngü var (hafta içi yüksek, hafta sonu düşük), bu yüzden SARIMAX (1,1,1)x(1,1,1,7) modeli kullanıldı. Son 49 günlük testte MAE 610,28 çıktı, linkteki mevsim 12 modeli 1130,98 verdi.')

paket = model_yukle('website_traffic_model.joblib')
sonuc = paket["sonuc"]
gecmis = gecmis_yukle(TUR, paket.get("carpan", 1))

ufuk = st.slider('Kaç gün ilerisini tahmin edeyim?', 1, 56, 28)
guven = st.select_slider("Güven düzeyi (yüzde)", options=[80, 90, 95], value=95)

kare = sonuc.get_forecast(ufuk).summary_frame(alpha=1 - guven / 100)
kare.index = tarihler(paket["son_tarih"], ufuk)
tablo = pd.DataFrame({
    "Tahmin": kare["mean"],
    "Alt sınır (yüzde " + str(guven) + ")": kare["mean_ci_lower"],
    "Üst sınır (yüzde " + str(guven) + ")": kare["mean_ci_upper"],
})

son_gercek = float(gecmis.iloc[-1])
c1, c2 = st.columns(2)
c1.metric("İlk adım tahmini", sayi(tablo["Tahmin"].iloc[0]), sayi(tablo["Tahmin"].iloc[0] - son_gercek) + " (son gerçek değere göre)")
c2.metric(str(ufuk) + ". adım tahmini", sayi(tablo["Tahmin"].iloc[-1]), sayi(tablo["Tahmin"].iloc[-1] - son_gercek) + " (son gerçek değere göre)")

grafik = pd.concat([gecmis.iloc[-90:], tablo], axis=1)
st.line_chart(grafik)
st.dataframe(tablo.round(2), use_container_width=True)
st.caption("Kullanılan model: " + str(paket["model_adi"]) + ". " + 'Aralık zamanla genişler, 4 haftadan uzak tahminlere güvenmeyin. Model haftalık deseni öğrenmiştir, ani kampanya ya da tatil etkilerini bilmez.')
