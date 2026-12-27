import json
from pathlib import Path
import numpy as np, pandas as pd, streamlit as st, tensorflow as tf
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
from gradcam import gradcam

ROOT = Path(__file__).parent
NAMA = json.loads((ROOT / "labels.json").read_text(encoding="utf-8"))
MODEL = ["CNN", "MobileNetV2"]
st.set_page_config(page_title="Kenali Rambu", layout="wide")
st.markdown("""<style>
.papan{background:#6b3f22;color:#fff;border:4px solid #fff;outline:8px solid #6b3f22;border-radius:14px;padding:24px 32px;margin:8px 8px 32px}
.papan h1{color:#fff;margin:0;padding:0 0 8px}
[data-testid="stSidebar"]{border-right:8px solid #6b3f22}
[data-testid="stMetric"]{background:#fbf6ee;border-top:8px solid #6b3f22;padding:14px}
</style>""", unsafe_allow_html=True)

@st.cache_resource
def muat(n):
    return tf.keras.models.load_model(ROOT / "models" / f"{n}.keras", compile=False)

def buka(f):
    return ImageOps.exif_transpose(Image.open(f)).convert("RGB")

def kecil(img):
    return np.array(img.resize((96, 96)))

def tebak(img):
    """Probabilitas CNN, MobileNetV2, dan Gabungan (tanpa Grad-CAM)."""
    x = kecil(img)[None].astype("float32")
    p = {n: muat(n)(x, training=False).numpy()[0] for n in MODEL}
    p["Gabungan"] = (p["CNN"] + p["MobileNetV2"]) / 2
    return {n: f"{NAMA[int(v.argmax())]} ({v.max():.1%})" for n, v in p.items()}

def judul(teks, isi):
    st.markdown(f'<div class="papan"><h1>{teks}</h1>{isi}</div>', unsafe_allow_html=True)

menu = st.sidebar.radio("Menu", ["Dasbor", "Periksa", "Banyak gambar", "Uji ketahanan", "Perbandingan", "Daftar rambu"])
csv = ROOT / "hasil" / "perbandingan.csv"

if menu == "Dasbor":
    judul("Selamat datang di Kenali Rambu", "Mengenali rambu lalu lintas dari gambar dengan CNN, MobileNetV2, dan Grad-CAM.")
    for k, (a, b) in zip(st.columns(3), [("Kelas rambu", 43), ("Model", 2), ("Kondisi uji ketahanan", 5)]):
        k.metric(a, b)
    st.subheader("Ringkasan proyek")
    st.write("Proyek ini membandingkan CNN buatan sendiri dengan MobileNetV2 (transfer learning) untuk mengenali 43 jenis rambu, dan menampilkan alasan visual jawabannya dengan Grad-CAM.")
    if csv.exists():
        t = pd.read_csv(csv)
        terbaik = t.loc[t["F1 (macro)"].idxmax()]
        st.subheader("Performa model pada data uji")
        for k, (_, b) in zip(st.columns(len(t)), t.iterrows()):
            k.metric(f"Accuracy {b['Model']}", f"{b['Accuracy']:.2%}")
            k.caption(f"Precision {b['Precision']:.2%} | Recall {b['Recall']:.2%} | F1 macro {b['F1 (macro)']:.2%}")
        st.bar_chart(t.set_index("Model")[["Accuracy", "Precision", "Recall", "F1 (macro)"]].T, stack=False, color=["#6b3f22", "#c58b4e"])
        st.info(f"Model dengan F1 macro tertinggi: {terbaik['Model']} ({terbaik['F1 (macro)']:.2%}).")
    st.subheader("Cara memakai")
    st.markdown("1. Buka menu **Periksa**, lalu unggah atau potret rambu.\n2. Perbesar sampai rambu memenuhi bingkai.\n3. Bandingkan jawaban kedua model.\n4. Lihat peta Grad-CAM: warna merah paling berpengaruh.")
    st.caption("Data: GTSRB (rambu lalu lintas Jerman). Gambar yang bukan rambu tetap diberi salah satu dari 43 nama.")

elif menu == "Periksa":
    judul("Rambu apa yang Anda lihat?", "Unggah atau potret sebuah rambu.")
    kamera = st.toggle("Gunakan kamera")
    f = st.camera_input("Foto rambu") if kamera else st.file_uploader("Unggah gambar", ["jpg", "jpeg", "png"])
    zum = st.slider("Perbesar ke tengah", 1.0, 3.0, 1.0, 0.1)
    batas = st.slider("Batas keyakinan", 0.0, 1.0, 0.7)
    if f:
        img = buka(f)
        s = int(min(img.size) / zum)
        x0, y0 = (img.width - s) // 2, (img.height - s) // 2
        img = img.crop((x0, y0, x0 + s, y0 + s))
        st.image(img, width=240)
        x, semua = kecil(img), {}
        kolom = st.columns(3)
        for k, n in zip(kolom, MODEL):
            peta, p = gradcam(muat(n), x)
            semua[n] = p
            with k:
                i = int(p.argmax())
                st.metric(n, f"{p[i]:.1%}")
                st.markdown(f"**{NAMA[i]}**")
                st.image(Image.fromarray(peta).resize((288, 288)), caption="Grad-CAM")
        r = (semua["CNN"] + semua["MobileNetV2"]) / 2
        with kolom[2]:
            st.metric("Gabungan", f"{r.max():.1%}")
            st.markdown(f"**{NAMA[int(r.argmax())]}**")
            top = r.argsort()[::-1][:3]
            st.dataframe(pd.DataFrame({"Rambu": [NAMA[i] for i in top], "Nilai": [f"{r[i]:.1%}" for i in top]}), hide_index=True)
        if r.max() < batas:
            st.warning("Keyakinan rendah. Coba foto yang lebih jelas.")

elif menu == "Banyak gambar":
    judul("Periksa banyak gambar", "Pilih beberapa gambar, lalu unduh hasilnya.")
    daftar = st.file_uploader("Pilih gambar", ["jpg", "jpeg", "png"], accept_multiple_files=True)
    if daftar:
        t = pd.DataFrame([{"Berkas": f.name, **tebak(buka(f))} for f in daftar])
        st.dataframe(t, hide_index=True)
        st.download_button("Unduh CSV", t.to_csv(index=False), "hasil_pemeriksaan.csv", "text/csv")

elif menu == "Uji ketahanan":
    judul("Uji ketahanan", "Apakah jawaban berubah saat gambar diganggu?")
    f = st.file_uploader("Unggah satu gambar", ["jpg", "jpeg", "png"])
    if f:
        g = buka(f).resize((288, 288))
        variasi = {"Asli": g, "Gelap": ImageEnhance.Brightness(g).enhance(0.4),
                   "Terang": ImageEnhance.Brightness(g).enhance(1.7),
                   "Buram": g.filter(ImageFilter.GaussianBlur(4)), "Miring": g.rotate(15)}
        for k, (n, v) in zip(st.columns(5), variasi.items()):
            k.image(v, caption=n)
        st.dataframe(pd.DataFrame([{"Kondisi": n, **tebak(v)} for n, v in variasi.items()]), hide_index=True)

elif menu == "Perbandingan":
    judul("Perbandingan model", "Performa pada data uji resmi.")
    if csv.exists():
        st.dataframe(pd.read_csv(csv), hide_index=True)
    for p in sorted((ROOT / "hasil").glob("*.png")):
        st.image(str(p), caption=p.stem.replace("_", " "))

else:
    judul("Daftar rambu", "43 rambu yang dikenali.")
    cari = st.text_input("Cari rambu")
    st.dataframe(pd.DataFrame({"Kelas": range(43), "Nama": NAMA}).query("Nama.str.contains(@cari, case=False, regex=False)", engine="python"), hide_index=True)
