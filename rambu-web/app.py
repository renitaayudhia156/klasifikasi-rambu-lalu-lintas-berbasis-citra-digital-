import base64, csv, io, json
from functools import lru_cache
from pathlib import Path
import numpy as np
import tensorflow as tf
from flask import Flask, jsonify, render_template, request, send_from_directory
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
from gradcam import gradcam

ROOT = Path(__file__).parent
NAMA = json.loads((ROOT / "labels.json").read_text(encoding="utf-8"))
MODEL = ["CNN", "MobileNetV2"]
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 32 * 1024 * 1024

@lru_cache
def muat(nama):
    return tf.keras.models.load_model(ROOT / "models" / f"{nama}.keras", compile=False)

def ke_url(arr):
    buf = io.BytesIO()
    Image.fromarray(arr).resize((288, 288)).save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

@app.get("/")
def beranda():
    csv_path = ROOT / "hasil" / "perbandingan.csv"
    tabel = list(csv.DictReader(csv_path.open())) if csv_path.exists() else []
    grafik = sorted(p.name for p in (ROOT / "hasil").glob("*.png"))
    return render_template("index.html", nama=NAMA, tabel=tabel, grafik=grafik)

@app.get("/hasil/<path:berkas>")
def hasil(berkas):
    return send_from_directory(ROOT / "hasil", berkas)

@app.post("/periksa")
def periksa():
    if "gambar" not in request.files:
        return jsonify(galat="Pilih gambar dulu."), 400
    try:
        img = ImageOps.exif_transpose(Image.open(request.files["gambar"])).convert("RGB")
    except Exception:
        return jsonify(galat="Berkas bukan gambar yang bisa dibaca."), 400
    x = np.array(img.resize((96, 96)))
    keluaran, semua = [], []
    for n in MODEL:
        if not (ROOT / "models" / f"{n}.keras").exists():
            return jsonify(galat=f"models/{n}.keras belum ada. Salin dari hasil Colab."), 503
        overlay, p = gradcam(muat(n), x)
        semua.append(p)
        top = p.argsort()[::-1][:3]
        keluaran.append({"model": n, "peta": ke_url(overlay),
                         "top": [{"nama": NAMA[i], "nilai": float(p[i])} for i in top]})
    rata = np.mean(semua, axis=0)
    keluaran.append({"model": "Gabungan", "peta": None,
                     "top": [{"nama": NAMA[i], "nilai": float(rata[i])} for i in rata.argsort()[::-1][:3]]})
    return jsonify(hasil=keluaran)

def baca(berkas):
    return ImageOps.exif_transpose(Image.open(berkas)).convert("RGB")

def tebak(daftar):
    """Tebakan CNN, MobileNetV2, dan Gabungan untuk setiap gambar."""
    x = np.stack([np.array(g.resize((96, 96))) for g in daftar]).astype("float32")
    p = {n: muat(n)(x, training=False).numpy() for n in MODEL}
    p["Gabungan"] = (p["CNN"] + p["MobileNetV2"]) / 2
    return [{n: {"nama": NAMA[int(v[i].argmax())], "nilai": float(v[i].max())} for n, v in p.items()}
            for i in range(len(daftar))]

def siap():
    return all((ROOT / "models" / f"{n}.keras").exists() for n in MODEL)

@app.post("/banyak")
def banyak():
    berkas = request.files.getlist("gambar")
    if not 1 <= len(berkas) <= 30:
        return jsonify(galat="Pilih 1 sampai 30 gambar."), 400
    if not siap():
        return jsonify(galat="Model belum ada di folder models."), 503
    try:
        daftar = [baca(f) for f in berkas]
    except Exception:
        return jsonify(galat="Ada berkas yang bukan gambar."), 400
    return jsonify(hasil=[{"berkas": f.filename, **h} for f, h in zip(berkas, tebak(daftar))])

@app.post("/tahan")
def tahan():
    if not siap():
        return jsonify(galat="Model belum ada di folder models."), 503
    try:
        g = baca(request.files["gambar"]).resize((288, 288))
    except Exception:
        return jsonify(galat="Pilih satu gambar yang valid."), 400
    variasi = {"Asli": g, "Gelap": ImageEnhance.Brightness(g).enhance(0.4),
               "Terang": ImageEnhance.Brightness(g).enhance(1.7),
               "Buram": g.filter(ImageFilter.GaussianBlur(4)), "Miring 15 derajat": g.rotate(15)}
    hasil = tebak(list(variasi.values()))
    return jsonify(hasil=[{"kondisi": k, "foto": ke_url(np.array(v)), **h}
                          for (k, v), h in zip(variasi.items(), hasil)])

if __name__ == "__main__":
    app.run(port=7860)
