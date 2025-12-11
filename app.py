import streamlit as st
import joblib
import pandas as pd
import time 

# 1. Load Model (Model yang sudah dikompresi)
@st.cache_resource 
def load_model():
    try:
        with st.spinner('Loading model super-compressed...'):
            time.sleep(1) 
            # PENTING: Pastikan nama file ini sudah benar
            model = joblib.load('random_forest_model_compressed.pkl')
            return model
    except Exception as e:
        st.error(f"ERROR KRITIS: Model gagal di-load. Pastikan file 'random_forest_model_compressed.pkl' ada di folder ini. Detail: {e}")
        return None

model = load_model()

# --- URUTAN FITUR (WAJIB SAMA PERSIS DENGAN df.head() lo!) ---
# Ini adalah 9 kolom yang lo gunakan saat rf_model.fit(X_train, y_train)
FEATURE_COLUMNS = [
    'gender', 'age', 'hypertension', 'heart_disease', 
    'smoking_history', 'bmi', 'HbA1c_level', 'blood_glucose_level', 'age_group'
]

# --- KONFIGURASI TAMPILAN ---
st.set_page_config(page_title="Prediksi Diabetes - Streamlit", layout="wide")
st.title("🏥 Aplikasi Prediksi Diabetes (Model 9 Fitur)")
st.markdown("---")

if model is None:
    st.warning("Aplikasi tidak bisa berjalan karena model gagal di-load.")

else:
    st.header("Input Data Pasien")
    
    with st.form("prediction_form"):
        # Layout 3 kolom buat 9 fitur
        col1, col2, col3 = st.columns(3)
        
        # Kolom Input KATEGORIKAL/Biner
        with col1:
            st.subheader("Biner & Kategori")
            gender = st.selectbox('Jenis Kelamin (gender)', options=[0, 1], format_func=lambda x: 'Pria (1)' if x == 1 else 'Wanita (0)', help="0 untuk wanita, 1 untuk pria.")
            hypertension = st.selectbox('Hipertensi', options=[0, 1], format_func=lambda x: 'Ya (1)' if x == 1 else 'Tidak (0)')
            heart_disease = st.selectbox('Penyakit Jantung', options=[0, 1], format_func=lambda x: 'Ya (1)' if x == 1 else 'Tidak (0)')
            
        # Kolom Input NUMERIK
        with col2:
            st.subheader("Data Numerik")
            age = st.number_input('Umur (age)', min_value=0.0, max_value=120.0, value=30.0)
            bmi = st.number_input('BMI (bmi)', min_value=0.0, max_value=70.0, value=25.0)
            HbA1c_level = st.number_input('Level HbA1c', min_value=0.0, max_value=15.0, value=5.7, help="Rata-rata gula darah 3 bulan terakhir.")
            
        # Kolom Input LAINNYA
        with col3:
            st.subheader("Data Lanjutan")
            # Cek nilai di df.head() (0, 1, 2, 3), jadi selectbox lebih aman
            age_group = st.selectbox('Kelompok Umur (age_group)', options=[0, 1, 2, 3], help="Ini adalah hasil binning dari kolom 'age' saat training. Pilih berdasarkan bin yang lo buat.")
            smoking_history = st.selectbox('Riwayat Merokok', options=[1, 2, 3, 4], help="Pilih kode yang lo gunakan (e.g. 1, 2, 3, 4).")
            blood_glucose_level = st.number_input('Gula Darah (blood_glucose_level)', min_value=0.0, max_value=400.0, value=140.0, help="Kadar glukosa darah saat ini.")
            
        st.markdown("---")
        submit_button = st.form_submit_button("Prediksi Hasil")

    # Logika Prediksi
    if submit_button:
        with st.spinner('Menganalisis data...'):
            time.sleep(1.5) 
            
            # Susun input data sesuai urutan kolom di FEATURE_COLUMNS
            input_data = [
                gender, age, hypertension, heart_disease, 
                smoking_history, bmi, HbA1c_level, blood_glucose_level, age_group
            ]
            
            # Buat DataFrame
            final_features = pd.DataFrame([input_data], columns=FEATURE_COLUMNS, dtype='float64')

            try:
                # Prediksi
                prediction = model.predict(final_features)[0]
                prediction_proba = model.predict_proba(final_features)[0]

                st.subheader("📊 Hasil Analisis")
                
                if prediction == 1:
                    st.error(f"Prediksi: **BERDIAMETER POSITIF** 🚨")
                    st.metric("Probabilitas Diabetes", f"{prediction_proba[1]*100:.2f}%")
                    st.warning("Segera konsultasi medis. Risiko tinggi.")
                else:
                    st.success(f"Prediksi: **BERDIAMETER NEGATIF** 👍")
                    st.metric("Probabilitas Tidak Diabetes", f"{prediction_proba[0]*100:.2f}%")
                    st.info("Risiko rendah berdasarkan data, namun gaya hidup sehat tetap prioritas!")
                
            except Exception as e:
                # Debugging error prediksi
                st.error(f"ERROR: Prediksi Gagal. Masalah ada di model atau input. Detail: {e}")
                st.json({'Input Columns Sent': list(final_features.columns), 'Expected Columns': FEATURE_COLUMNS})