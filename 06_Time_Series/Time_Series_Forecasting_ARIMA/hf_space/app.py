from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

KLASOR = Path(__file__).parent
TUR = 'hisse'
st.set_page_config(page_title='Google Hisse Fiyatı Tahmini (ARIMA)', layout="centered")


@st.cache_resource
def model_yukle(dosya):
    return joblib.load(KLASOR / "models" / dosya)


@st.cache_data
def gecmis_yukle(tur, carpan):
    if tur == "hisse":
        df = pd.read_csv(KLASOR / 'goog_yf.csv', parse_dates=["Date"])
        return (df.set_index("Date")["Close"] * carpan).rename("Geçmiş")
    if tur == "gun":
        df = pd.read_csv(KLASOR / 'goog_yf.csv')
        df["Date"] = pd.to_datetime(df["Date"], format="%d/%m/%Y")
        return df.set_index("Date")["Views"].rename("Geçmiş")
    df = pd.read_csv(KLASOR / 'goog_yf.csv')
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


st.title('Google Hisse Fiyatı Tahmini (ARIMA)')
st.write("Zafer Acar'ın Yapay Zeka Kampı ödevi. Modelin nasıl kurulduğu Time_Series_Forecasting_ARIMA.ipynb defterinde adım adım anlatılıyor.")
st.write('Google (Alphabet) hisse fiyatının önümüzdeki işlem günleri için tahminini ve belirsizlik aralığını gösterir. Veri: 252 işlem günü (21 Haziran 2021 ile 17 Haziran 2022, fiyat 20 ile çarpılmış kapanış). Seçilen model ARIMA(0,1,0), yani rastgele yürüyüş: hisse fiyatında yakalanacak bir düzen bulunamadı. Tahmin son fiyatı ileri taşır, asıl bilgi aralığın genişliğidir. Öğrenme amaçlıdır, yatırım tavsiyesi değildir.')

paket = model_yukle('google_arima_model.joblib')
sonuc = paket["sonuc"]
gecmis = gecmis_yukle(TUR, paket.get("carpan", 1))

ufuk = st.slider('Kaç işlem günü ilerisini tahmin edeyim?', 1, 30, 10)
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

grafik = pd.concat([gecmis.iloc[-60:], tablo], axis=1)
st.line_chart(grafik)
st.dataframe(tablo.round(2), use_container_width=True)
st.caption("Kullanılan model: " + str(paket["model_adi"]) + ". " + 'Test kümesinde bu model son fiyatı tekrarlayan basit tahminle aynı hatayı verdi (MAE 72,95). Link modeli SARIMA(5,1,2)x(5,1,2,12) testte yaklaşık yüzde 75 daha kötüydü.')
