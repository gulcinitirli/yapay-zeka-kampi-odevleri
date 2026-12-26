from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

KLASOR = Path(__file__).parent
TUR = 'ceyrek'
st.set_page_config(page_title='Netflix Abone Sayısı Tahmini', layout="centered")


@st.cache_resource
def model_yukle(dosya):
    return joblib.load(KLASOR / "models" / dosya)


@st.cache_data
def gecmis_yukle(tur, carpan):
    if tur == "hisse":
        df = pd.read_csv(KLASOR / 'netflix_subscriptions.csv', parse_dates=["Date"])
        return (df.set_index("Date")["Close"] * carpan).rename("Geçmiş")
    if tur == "gun":
        df = pd.read_csv(KLASOR / 'netflix_subscriptions.csv')
        df["Date"] = pd.to_datetime(df["Date"], format="%d/%m/%Y")
        return df.set_index("Date")["Views"].rename("Geçmiş")
    df = pd.read_csv(KLASOR / 'netflix_subscriptions.csv')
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


st.title('Netflix Abone Sayısı Tahmini')
st.write("Zafer Acar'ın Yapay Zeka Kampı ödevi. Modelin nasıl kurulduğu Netflix_Subscriptions_Forecasting.ipynb defterinde adım adım anlatılıyor.")
st.write("Netflix'in çeyreklik abone sayısını (milyon) önümüzdeki çeyrekler için tahmin eder. Veri: 42 çeyrek (Nisan 2013 ile Temmuz 2023). Model ARIMA(1,1,0)x(1,0,0,4) artış ekli: çeyreklik veride yıllık döngü ve sabit bir artış var. Son 8 çeyreklik testte MAE 4,18 milyon çıktı, linkteki ARIMA(1,1,1) modeli 5,43 verdi.")

paket = model_yukle('netflix_arima_model.joblib')
sonuc = paket["sonuc"]
gecmis = gecmis_yukle(TUR, paket.get("carpan", 1))

ufuk = st.slider('Kaç çeyrek ilerisini tahmin edeyim?', 1, 12, 8)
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

grafik = pd.concat([gecmis.iloc[-24:], tablo], axis=1)
st.line_chart(grafik)
st.dataframe(tablo.round(2), use_container_width=True)
st.caption("Kullanılan model: " + str(paket["model_adi"]) + ". " + 'Test yalnız 8 çeyrektir. 2022 ortasındaki gibi bir duraklama olursa model bunu önceden göremez, uzak çeyreklerde aralık hızla genişler.')
