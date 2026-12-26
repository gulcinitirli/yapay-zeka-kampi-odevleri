from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

KLASOR = Path(__file__).parent
st.set_page_config(page_title="Kredi Onayı Tahmini", layout="centered")


@st.cache_resource
def model_yukle(dosya):
    return joblib.load(KLASOR / "models" / dosya)


st.title("Kredi Onayı Tahmini")
st.write("Zafer Acar'ın Yapay Zeka Kampı ödevi. Modelin nasıl kurulduğu Loan_Approval_Prediction.ipynb defterinde adım adım anlatılıyor.")
st.write("Veri: 614 kredi başvurusu. Başvurunun onaylanma olasılığı tahmin edilir. Kredi geçmişi sonucu en çok etkileyen bilgidir.")

secim = st.radio(
    "Model",
    ["Sade model (yalnızca kredi geçmişi)", "Tam model (11 bilgi)"],
    horizontal=True,
)
sade = secim.startswith("Sade")
paket = model_yukle("loan_approval_model.joblib" if sade else "loan_approval_full_model.joblib")

kredi_gecmisi = st.selectbox("Kredi geçmişi (Credit_History)", [1, 0], format_func=lambda v: "Uygun (1)" if v == 1 else "Uygun değil (0)")
bilgi = {"Credit_History": float(kredi_gecmisi)}

if not sade:
    sol, sag = st.columns(2)
    bilgi["Gender"] = sol.selectbox("Cinsiyet (Gender)", ["Male", "Female"])
    bilgi["Married"] = sag.selectbox("Evli mi (Married)", ["Yes", "No"])
    bilgi["Dependents"] = sol.selectbox("Bakmakla yükümlü kişi (Dependents)", ["0", "1", "2", "3+"])
    bilgi["Education"] = sag.selectbox("Eğitim (Education)", ["Graduate", "Not Graduate"])
    bilgi["Self_Employed"] = sol.selectbox("Serbest çalışan mı (Self_Employed)", ["No", "Yes"])
    bilgi["Property_Area"] = sag.selectbox("Konut bölgesi (Property_Area)", ["Urban", "Semiurban", "Rural"])
    bilgi["ApplicantIncome"] = sol.number_input("Başvuran geliri (ApplicantIncome)", min_value=0.0, max_value=100000.0, value=5000.0, step=100.0)
    bilgi["CoapplicantIncome"] = sag.number_input("Ortak başvuran geliri (CoapplicantIncome)", min_value=0.0, max_value=50000.0, value=0.0, step=100.0)
    bilgi["LoanAmount"] = sol.number_input("Kredi tutarı, bin birim (LoanAmount)", min_value=1.0, max_value=800.0, value=128.0, step=1.0)
    bilgi["Loan_Amount_Term"] = sag.number_input("Vade, ay (Loan_Amount_Term)", min_value=12.0, max_value=480.0, value=360.0, step=12.0)

girdi = pd.DataFrame([bilgi])[paket["ozellikler"]]
model = paket["model"]
onay_olasiligi = float(model.predict_proba(girdi)[0][list(model.classes_).index(1)])

st.metric("Onay olasılığı", f"{onay_olasiligi * 100:.1f} yüzde")
if onay_olasiligi >= 0.5:
    st.success("Model bu başvuruyu onaylar.")
else:
    st.error("Model bu başvuruyu reddeder.")
st.caption(f"Kullanılan model: {paket['model_adi']}. Sade modelde yalnızca kredi geçmişine bakıldığı için sonuç iki değerden birini alır.")
