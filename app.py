import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# Konfigurasi halaman
st.set_page_config(page_title="Deteksi Emosi Wajah", page_icon="🎭")

st.title("🎭 Deteksi Emosi Wajah (CNN)")
st.write("Upload gambar wajah untuk memprediksi emosi: Angry, Happy, Neutral, atau Sad.")

# Load model (gunakan cache agar model tidak diload ulang setiap ada interaksi)
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("emotion_model.keras")

try:
    model = load_model()
except Exception as e:
    st.error(f"Gagal memuat model. Pastikan file 'emotion_model.keras' ada di direktori yang sama. Error: {e}")
    st.stop()

class_names = ['angry', 'happy', 'neutral', 'sad']

# Komponen uploader gambar
uploaded_file = st.file_uploader("Pilih gambar...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Buka dan tampilkan gambar
    image = Image.open(uploaded_file).convert('RGB')
    st.image(image, caption="Gambar yang diupload", width=300)
    
    with st.spinner("Memproses prediksi..."):
        # Preprocessing: Resize ke 224x224 sesuai input_shape model
        img = image.resize((224, 224))
        img_array = np.array(img)
        
        # Tambahkan dimensi batch (menjadi 1, 224, 224, 3)
        img_array = np.expand_dims(img_array, axis=0)
        
        # Eksekusi prediksi
        predictions = model.predict(img_array)
        predicted_class = class_names[np.argmax(predictions)]
        confidence = np.max(predictions) * 100
        
    # Tampilkan hasil
    st.success(f"**Hasil Prediksi: {predicted_class.upper()}** (Akurasi: {confidence:.2f}%)")