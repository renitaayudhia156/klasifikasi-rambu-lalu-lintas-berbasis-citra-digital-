# Klasifikasi Rambu Lalu Lintas (CNN, MobileNetV2, Grad-CAM)

## Deskripsi proyek
Latar belakang dan tujuan: (tulis dengan kata-katamu).
Dataset: https://www.kaggle.com/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign

## Sebelum menjalankan
Dari `proyek_rambu.zip` (hasil Colab), salin `models/` dan `hasil/` ke folder ini.
Samakan versi tensorflow, keras, dan numpy di `requirements.txt` dengan yang ada di zip.

## Instalasi dan menjalankan
    python -m venv .venv
    .venv\Scripts\activate          (Mac/Linux: source .venv/bin/activate)
    pip install -r requirements.txt
    python app.py
Buka http://localhost:7860

## Model
CNN 4 blok konvolusi, dan MobileNetV2 transfer learning dengan fine-tuning.
Gabungan (ensemble): rata-rata probabilitas kedua model.

## Hasil dan analisis
(tempel tabel, grafik, dan analisis)

## Live demo
(isi link)
