import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# Konfigurasi halaman
st.set_page_config(page_title="Perbandingan Deteksi Emosi", page_icon="🎭", layout="wide")

st.title("🎭 Perbandingan 3 Algoritma Deteksi Emosi")
st.write("Sistem akan memprediksi menggunakan CNN, MobileNetV2, dan ResNet50 secara bersamaan.")

# Fungsi untuk memuat semua model
@st.cache_resource
def load_all_models():
    # Pastikan nama file ini sesuai dengan yang Anda simpan di direktori
    cnn_model = tf.keras.models.load_model("emotion_model.keras")
    mobilenet_model = tf.keras.models.load_model("mobilenet_model.keras")
    resnet_model = tf.keras.models.load_model("resnet50_model.keras")
    return cnn_model, mobilenet_model, resnet_model

try:
    model_cnn, model_mobilenet, model_resnet = load_all_models()
    class_names = ['angry', 'happy', 'neutral', 'sad']
except Exception as e:
    st.error(f"Gagal memuat model. Pastikan semua file .keras ada. Error: {e}")
    st.stop()

uploaded_file = st.file_uploader("Pilih gambar wajah...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert('RGB')
    
    # Tampilkan gambar utama di tengah
    col_img1, col_img2, col_img3 = st.columns([1, 2, 1])
    with col_img2:
        st.image(image, caption="Gambar yang diupload", use_container_width=True)
    
    with st.spinner("Menghitung prediksi dari ketiga algoritma..."):
        # Preprocessing (sesuaikan ukuran target jika berbeda tiap model)
        img_resized = image.resize((224, 224))
        img_array = np.array(img_resized)
        img_array = np.expand_dims(img_array, axis=0)
        
        # Prediksi CNN
        pred_cnn = model_cnn.predict(img_array)
        res_cnn = class_names[np.argmax(pred_cnn)]
        conf_cnn = np.max(pred_cnn) * 100

        # Prediksi MobileNetV2
        pred_mob = model_mobilenet.predict(img_array)
        res_mob = class_names[np.argmax(pred_mob)]
        conf_mob = np.max(pred_mob) * 100

        # Prediksi ResNet50
        pred_res = model_resnet.predict(img_array)
        res_res = class_names[np.argmax(pred_res)]
        conf_res = np.max(pred_res) * 100

    # Menampilkan hasil dalam 3 kolom berdampingan
    st.divider()
    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("CNN Custom")
        st.metric(label="Prediksi", value=res_cnn.upper())
        st.write(f"Akurasi: {conf_cnn:.2f}%")

    with col2:
        st.subheader("MobileNetV2")
        st.metric(label="Prediksi", value=res_mob.upper())
        st.write(f"Akurasi: {conf_mob:.2f}%")

    with col3:
        st.subheader("ResNet50")
        st.metric(label="Prediksi", value=res_res.upper())
        st.write(f"Akurasi: {conf_res:.2f}%")