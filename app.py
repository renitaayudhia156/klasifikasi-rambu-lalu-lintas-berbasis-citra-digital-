import json
from pathlib import Path
import numpy as np, pandas as pd, streamlit as st, tensorflow as tf
from PIL import Image
from gradcam import gradcam

ROOT = Path(__file__).parent
st.set_page_config(page_title="Klasifikasi Rambu Lalu Lintas", page_icon="🚦", layout="wide")
NAMA = json.loads((ROOT / "labels.json").read_text())

@st.cache_resource
def muat(n):
    return tf.keras.models.load_model(ROOT / "models" / f"{n}.keras", compile=False)

st.title("🚦 Klasifikasi Rambu Lalu Lintas")
st.caption("CNN vs MobileNetV2 dengan visualisasi Grad-CAM (dataset GTSRB, 43 kelas)")
sumber = st.sidebar.radio("Sumber gambar", ["Unggah file", "Kamera"])
batas = st.sidebar.slider("Ambang keyakinan", 0.0, 1.0, 0.7)
file = st.file_uploader("Unggah foto rambu", type=["jpg", "jpeg", "png"]) if sumber == "Unggah file" else st.camera_input("Foto rambu")
st.info("Potong gambar agar rambu memenuhi sebagian besar bingkai.")

if file:
    img = Image.open(file).convert("RGB")
    st.image(img, caption="Input", width=250)
    x = np.array(img.resize((96, 96)))
    for kolom, n in zip(st.columns(2), ["CNN", "MobileNetV2"]):
        with kolom:
            overlay, p = gradcam(muat(n), x)
            top = p.argsort()[::-1][:5]
            st.subheader(n)
            st.metric(NAMA[top[0]], f"{p[top[0]]:.1%}")
            if p[top[0]] < batas:
                st.warning("Keyakinan rendah, hasil mungkin tidak tepat.")
            st.image(overlay, caption="Grad-CAM", width=300)
            st.bar_chart(pd.DataFrame({"Probabilitas": p[top]}, index=[NAMA[i] for i in top]))

with st.expander("Perbandingan performa pada data uji"):
    st.dataframe(pd.read_csv(ROOT / "hasil" / "perbandingan.csv"))
