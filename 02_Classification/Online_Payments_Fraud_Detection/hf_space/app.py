from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

KLASOR = Path(__file__).parent
st.set_page_config(page_title="Online Ödeme Dolandırıcılığı Tespiti", layout="centered")


@st.cache_resource
def model_yukle(dosya):
    return joblib.load(KLASOR / "models" / dosya)


def ozellik_uret(tur, tutar, gonderen_once, gonderen_sonra, alici_once, alici_sonra, sutunlar):
    satir = pd.DataFrame([{
        "amount": tutar,
        "oldbalanceOrg": gonderen_once,
        "newbalanceOrig": gonderen_sonra,
        "oldbalanceDest": alici_once,
        "newbalanceDest": alici_sonra,
        "hata_gonderen": gonderen_sonra + tutar - gonderen_once,
        "hata_alici": alici_once + tutar - alici_sonra,
    }])
    for t in ["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]:
        satir["type_" + t] = float(tur == t)
    return satir[sutunlar]


st.title("Online Ödeme Dolandırıcılığı Tespiti")
st.write("Zafer Acar'ın Yapay Zeka Kampı ödevi. Modelin nasıl kurulduğu Online_Payments_Fraud_Detection.ipynb defterinde adım adım anlatılıyor.")
st.write("Veri: PaySim simülasyonundan 636.262 işlemlik örnek, dolandırıcılık oranı yüzde 0,129. Model bakiyelerdeki tutarsızlığa bakar. Bu simülasyon verisi olduğu için sonuçlar gerçek bir bankaya aynen taşınamaz.")

paket = model_yukle("fraud_detection_model.joblib")

ornekler = {
    "Sıradan bir ödeme": ("PAYMENT", 9839.64, 170136.0, 160296.36, 0.0, 0.0),
    "Hesabı boşaltan transfer": ("TRANSFER", 181000.0, 181000.0, 0.0, 0.0, 0.0),
    "Hesabı boşaltan nakit çekim": ("CASH_OUT", 229133.94, 229133.94, 0.0, 5083.0, 234216.94),
    "Kendim gireceğim": None,
}
secim = st.selectbox("Örnek işlem", list(ornekler))
varsayilan = ornekler[secim] or ("TRANSFER", 5000.0, 20000.0, 15000.0, 0.0, 5000.0)

turler = ["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]
sol, sag = st.columns(2)
tur = sol.selectbox("İşlem türü (type)", turler, index=turler.index(varsayilan[0]))
tutar = sag.number_input("Tutar (amount)", min_value=0.0, value=float(varsayilan[1]), step=100.0)
g_once = sol.number_input("Gönderen bakiyesi, işlemden önce (oldbalanceOrg)", min_value=0.0, value=float(varsayilan[2]), step=100.0)
g_sonra = sag.number_input("Gönderen bakiyesi, işlemden sonra (newbalanceOrig)", min_value=0.0, value=float(varsayilan[3]), step=100.0)
a_once = sol.number_input("Alıcı bakiyesi, işlemden önce (oldbalanceDest)", min_value=0.0, value=float(varsayilan[4]), step=100.0)
a_sonra = sag.number_input("Alıcı bakiyesi, işlemden sonra (newbalanceDest)", min_value=0.0, value=float(varsayilan[5]), step=100.0)
esik = st.slider("Alarm eşiği", min_value=0.1, max_value=0.9, value=float(paket["esik"]), step=0.1)

girdi = ozellik_uret(tur, tutar, g_once, g_sonra, a_once, a_sonra, paket["ozellikler"])
olasilik = float(paket["model"].predict_proba(girdi)[0][1])

st.metric("Dolandırıcılık olasılığı", f"{olasilik * 100:.1f} yüzde")
if olasilik >= esik:
    st.error("Alarm: işlem şüpheli.")
else:
    st.success("İşlem normal görünüyor.")
st.caption(f"Kullanılan model: {paket['model_adi']}. Eşik {esik:.1f}. Gönderen hata değeri {float(girdi['hata_gonderen'].iloc[0]):.2f}, alıcı hata değeri {float(girdi['hata_alici'].iloc[0]):.2f}. Gönderen hatası sıfırsa bakiye düşüşü tutarla uyumlu demektir.")
