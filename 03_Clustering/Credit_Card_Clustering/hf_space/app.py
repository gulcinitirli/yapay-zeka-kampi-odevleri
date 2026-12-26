from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

KLASOR = Path(__file__).parent
st.set_page_config(page_title="Kredi Kartı Müşteri Kümeleme", layout="centered")


@st.cache_resource
def model_yukle(dosya):
    return joblib.load(KLASOR / "models" / dosya)


st.title("Kredi Kartı Müşteri Kümeleme")
st.write("Zafer Acar'ın Yapay Zeka Kampı ödevi. Modelin nasıl kurulduğu Credit_Card_Clustering.ipynb defterinde adım adım anlatılıyor.")
st.write("Veri: 8950 kredi kartı müşterisinin son 6 aylık davranışı. Model müşteriyi 4 kümeden birine atar. Kümeler yaklaşık gruplardır, veride keskin bir küme sınırı yoktur.")

paket = model_yukle("credit_card_clustering_model.joblib")
ozet = paket["girdi_ozeti"]
orta = ozet["median"]

st.subheader("Ana bilgiler")
sol, sag = st.columns(2)
bilgi = {}
bilgi["BALANCE"] = sol.number_input("Bakiye (BALANCE)", min_value=0.0, max_value=20000.0, value=float(orta["BALANCE"]), step=50.0)
bilgi["PURCHASES"] = sag.number_input("Toplam alışveriş tutarı (PURCHASES)", min_value=0.0, max_value=50000.0, value=float(orta["PURCHASES"]), step=50.0)
bilgi["ONEOFF_PURCHASES"] = sol.number_input("Tek çekim alışveriş (ONEOFF_PURCHASES)", min_value=0.0, max_value=45000.0, value=float(orta["ONEOFF_PURCHASES"]), step=50.0)
bilgi["INSTALLMENTS_PURCHASES"] = sag.number_input("Taksitli alışveriş (INSTALLMENTS_PURCHASES)", min_value=0.0, max_value=25000.0, value=float(orta["INSTALLMENTS_PURCHASES"]), step=50.0)
bilgi["CASH_ADVANCE"] = sol.number_input("Nakit avans (CASH_ADVANCE)", min_value=0.0, max_value=50000.0, value=float(orta["CASH_ADVANCE"]), step=50.0)
bilgi["PURCHASES_TRX"] = sag.number_input("Alışveriş işlem sayısı (PURCHASES_TRX)", min_value=0, max_value=400, value=int(orta["PURCHASES_TRX"]), step=1)
bilgi["CREDIT_LIMIT"] = sol.number_input("Kredi limiti (CREDIT_LIMIT)", min_value=50.0, max_value=30000.0, value=float(orta["CREDIT_LIMIT"]), step=100.0)
bilgi["PAYMENTS"] = sag.number_input("Yapılan ödemeler (PAYMENTS)", min_value=0.0, max_value=55000.0, value=float(orta["PAYMENTS"]), step=50.0)

with st.expander("Diğer 9 özellik (varsayılan olarak veri ortancasıdır)"):
    s2, g2 = st.columns(2)
    bilgi["BALANCE_FREQUENCY"] = s2.number_input("Bakiye güncelleme sıklığı (BALANCE_FREQUENCY)", min_value=0.0, max_value=1.0, value=float(orta["BALANCE_FREQUENCY"]), step=0.05)
    bilgi["PURCHASES_FREQUENCY"] = g2.number_input("Alışveriş sıklığı (PURCHASES_FREQUENCY)", min_value=0.0, max_value=1.0, value=float(orta["PURCHASES_FREQUENCY"]), step=0.05)
    bilgi["ONEOFF_PURCHASES_FREQUENCY"] = s2.number_input("Tek çekim sıklığı (ONEOFF_PURCHASES_FREQUENCY)", min_value=0.0, max_value=1.0, value=float(orta["ONEOFF_PURCHASES_FREQUENCY"]), step=0.05)
    bilgi["PURCHASES_INSTALLMENTS_FREQUENCY"] = g2.number_input("Taksit sıklığı (PURCHASES_INSTALLMENTS_FREQUENCY)", min_value=0.0, max_value=1.0, value=float(orta["PURCHASES_INSTALLMENTS_FREQUENCY"]), step=0.05)
    bilgi["CASH_ADVANCE_FREQUENCY"] = s2.number_input("Nakit avans sıklığı (CASH_ADVANCE_FREQUENCY)", min_value=0.0, max_value=1.5, value=float(orta["CASH_ADVANCE_FREQUENCY"]), step=0.05)
    bilgi["CASH_ADVANCE_TRX"] = g2.number_input("Nakit avans işlem sayısı (CASH_ADVANCE_TRX)", min_value=0, max_value=125, value=int(orta["CASH_ADVANCE_TRX"]), step=1)
    bilgi["MINIMUM_PAYMENTS"] = s2.number_input("Asgari ödemeler (MINIMUM_PAYMENTS)", min_value=0.0, max_value=80000.0, value=float(orta["MINIMUM_PAYMENTS"]), step=50.0)
    bilgi["PRC_FULL_PAYMENT"] = g2.number_input("Borcun tamamını ödeme oranı (PRC_FULL_PAYMENT)", min_value=0.0, max_value=1.0, value=float(orta["PRC_FULL_PAYMENT"]), step=0.05)
    bilgi["TENURE"] = s2.number_input("Kart süresi, ay (TENURE)", min_value=6, max_value=12, value=int(orta["TENURE"]), step=1)

girdi = pd.DataFrame([bilgi])[paket["ozellikler"]]
kume = int(paket["model"].predict(girdi)[0])
ad = paket["kume_adlari"][kume]
profil = paket["kume_profili"]

st.metric("Müşterinin kümesi", f"{kume}: {ad}")
st.write(f"Bu kümede {int(profil.loc[kume, 'musteri_sayisi'])} müşteri var (yüzde {profil.loc[kume, 'yuzde']}).")

karsilastirma = pd.DataFrame({
    "Girdiğiniz değer": girdi.iloc[0][["BALANCE", "PURCHASES", "ONEOFF_PURCHASES", "INSTALLMENTS_PURCHASES", "CASH_ADVANCE", "PURCHASES_TRX", "CREDIT_LIMIT", "PAYMENTS"]],
    "Kümenin ortancası": profil.loc[kume, ["BALANCE", "PURCHASES", "ONEOFF_PURCHASES", "INSTALLMENTS_PURCHASES", "CASH_ADVANCE", "PURCHASES_TRX", "CREDIT_LIMIT", "PAYMENTS"]],
})
st.dataframe(karsilastirma)
st.bar_chart(profil["musteri_sayisi"].rename(index=paket["kume_adlari"]))
st.caption(f"Kullanılan model: {paket['model_adi']}. Girdi ortancası verinin ortancasıdır. Küme ortancaları ve boyutları 8950 müşteriden hesaplandı.")
