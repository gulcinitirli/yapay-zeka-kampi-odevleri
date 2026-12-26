from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

KLASOR = Path(__file__).parent
st.set_page_config(page_title="Kredi Skoru Sınıflandırma", layout="centered")


@st.cache_resource
def model_yukle(dosya):
    return joblib.load(KLASOR / "models" / dosya)


st.title("Kredi Skoru Sınıflandırma")
st.write("Zafer Acar'ın Yapay Zeka Kampı ödevi. Modelin nasıl kurulduğu Credit_Score_Classification.ipynb defterinde adım adım anlatılıyor.")
st.write("Veri: 12.500 müşterinin 8 aylık kaydı (100.000 satır). Model müşteriyi Poor, Standard ya da Good olarak sınıflar. Müşteriye göre ayrılmış test kümesinde doğruluk yaklaşık yüzde 70,5 civarındadır, yani sonuç kesin bir karar değil bir tahmindir.")

paket = model_yukle("credit_score_model.joblib")

sol, sag = st.columns(2)
bilgi = {}
bilgi["Annual_Income"] = sol.number_input("Yıllık gelir (Annual_Income)", min_value=0.0, max_value=200000.0, value=40000.0, step=1000.0)
bilgi["Monthly_Inhand_Salary"] = sag.number_input("Aylık net maaş (Monthly_Inhand_Salary)", min_value=0.0, max_value=15000.0, value=3300.0, step=100.0)
bilgi["Num_Bank_Accounts"] = sol.number_input("Banka hesabı sayısı (Num_Bank_Accounts)", min_value=0, max_value=11, value=4, step=1)
bilgi["Num_Credit_Card"] = sag.number_input("Kredi kartı sayısı (Num_Credit_Card)", min_value=0, max_value=11, value=4, step=1)
bilgi["Interest_Rate"] = sol.number_input("Faiz oranı (Interest_Rate)", min_value=1, max_value=34, value=14, step=1)
bilgi["Num_of_Loan"] = sag.number_input("Kredi sayısı (Num_of_Loan)", min_value=0, max_value=9, value=3, step=1)
bilgi["Delay_from_due_date"] = sol.number_input("Ortalama gecikme günü (Delay_from_due_date)", min_value=-5, max_value=70, value=15, step=1)
bilgi["Num_of_Delayed_Payment"] = sag.number_input("Geciken ödeme sayısı (Num_of_Delayed_Payment)", min_value=0, max_value=28, value=10, step=1)
karisim = sol.selectbox("Kredi karması (Credit_Mix)", ["Bad", "Standard", "Good"], index=1)
bilgi["Credit_Mix"] = {"Bad": 0.0, "Standard": 1.0, "Good": 2.0}[karisim]
bilgi["Outstanding_Debt"] = sag.number_input("Kalan borç (Outstanding_Debt)", min_value=0.0, max_value=5000.0, value=1400.0, step=50.0)
bilgi["Credit_History_Age"] = sol.number_input("Kredi geçmişi, ay (Credit_History_Age)", min_value=1, max_value=404, value=220, step=1)
bilgi["Monthly_Balance"] = sag.number_input("Aylık bakiye (Monthly_Balance)", min_value=0.0, max_value=1600.0, value=330.0, step=10.0)
bilgi["Age"] = sol.number_input("Yaş (Age)", min_value=14, max_value=70, value=34, step=1)
bilgi["Credit_Utilization_Ratio"] = sag.number_input("Kredi kullanım oranı (Credit_Utilization_Ratio)", min_value=20.0, max_value=50.0, value=32.0, step=0.5)
bilgi["Num_Credit_Inquiries"] = sol.number_input("Kredi sorgulama sayısı (Num_Credit_Inquiries)", min_value=0, max_value=20, value=5, step=1)
bilgi["Changed_Credit_Limit"] = sag.number_input("Limit değişimi (Changed_Credit_Limit)", min_value=-7.0, max_value=40.0, value=10.0, step=0.5)
bilgi["Total_EMI_per_month"] = sol.number_input("Aylık toplam taksit (Total_EMI_per_month)", min_value=0.0, max_value=1800.0, value=100.0, step=10.0)
bilgi["Amount_invested_monthly"] = sag.number_input("Aylık yatırım (Amount_invested_monthly)", min_value=0.0, max_value=2000.0, value=150.0, step=10.0)
asgari = sol.selectbox("Asgari ödemeyi yapıyor mu (Payment_of_Min_Amount)", ["Yes", "No", "NM"], index=0)
bilgi["pma_Yes"] = float(asgari == "Yes")
bilgi["pma_No"] = float(asgari == "No")

girdi = pd.DataFrame([bilgi])[paket["ozellikler"]]
olasilik = pd.Series(paket["model"].predict_proba(girdi)[0], index=paket["siniflar"])
tahmin = olasilik.idxmax()

st.metric("Tahmin edilen kredi skoru", tahmin)
st.bar_chart(olasilik.reindex(["Poor", "Standard", "Good"]))
st.caption(f"Kullanılan model: {paket['model_adi']}. Payment_of_Min_Amount için NM seçilirse iki gösterge de sıfır olur (verideki NM değeri).")
