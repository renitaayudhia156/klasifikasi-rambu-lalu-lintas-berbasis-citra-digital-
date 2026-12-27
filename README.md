# Klasifikasi Rambu Lalu Lintas dengan CNN, MobileNetV2, dan Grad-CAM

## Deskripsi Proyek
Pengenalan rambu lalu lintas penting untuk sistem bantuan pengemudi. Proyek ini membandingkan CNN buatan sendiri
dengan MobileNetV2 (transfer learning) dan menampilkan alasan visual prediksi memakai Grad-CAM.

Dataset: [GTSRB - Kaggle](https://www.kaggle.com/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign)
(43 kelas, maksimal 500 citra latih per kelas, split per track, data uji resmi 12630 citra).

## Instalasi dan Menjalankan
    pip install -r requirements.txt
    streamlit run app.py

Alternatif dengan PDM:

    pdm init -n
    pdm add -r requirements.txt
    pdm run streamlit run app.py

## Deskripsi Model
- CNN: 4 blok Conv-BatchNorm-ReLU, Global Average Pooling, Dropout.
- MobileNetV2: bobot ImageNet, dibekukan lalu fine-tuning 30 layer terakhir.

## Hasil dan Analisis
| Model       |   Accuracy |   Precision |   Recall |   F1 (macro) |   Parameter |   Ukuran (MB) |
|:------------|-----------:|------------:|---------:|-------------:|------------:|--------------:|
| CNN         |     0.8525 |      0.852  |   0.8045 |       0.8076 |      247435 |           3   |
| MobileNetV2 |     0.7029 |      0.6652 |   0.6365 |       0.6268 |     2313067 |          22.4 |

![Perbandingan](hasil/perbandingan.png)
![Kurva CNN](hasil/kurva_CNN.png)
![Kurva MobileNetV2](hasil/kurva_MobileNetV2.png)
![Grad-CAM](hasil/gradcam.png)

**Analisis:** 

**Model terbaik.** CNN lebih unggul daripada MobileNetV2 di semua metrik pada data uji, dengan accuracy 85,25% berbanding 70,29% dan F1 macro 80,76% berbanding 62,68%. CNN juga jauh lebih ringan (247 ribu parameter, 3 MB) dibanding MobileNetV2 (2,3 juta parameter, 22,4 MB), sehingga lebih cocok untuk deployment.

**Kurva training.** Pada CNN, akurasi validasi sempat naik turun, tetapi secara umum terus meningkat hingga sekitar 81% dan jaraknya dengan akurasi latih mengecil. Ini menunjukkan CNN masih mungkin membaik jika epoch ditambah. Pada MobileNetV2, akurasi latih mencapai sekitar 92% sedangkan validasi hanya sekitar 71%, yang menandakan overfitting.

**Kemungkinan penyebab.** Input 96×96 lebih kecil daripada ukuran yang umum untuk bobot ImageNet, hanya 30 layer terakhir yang di-fine-tune, dan fitur dari foto umum belum tentu cocok untuk rambu yang kecil dan buram. Dugaan ini belum diuji lewat eksperimen terpisah.

**Kelas yang sering tertukar (CNN).**
- "Awas salju/es" sering diprediksi sebagai "Prioritas di persimpangan".
- "Lurus atau kiri" sering diprediksi sebagai "Wajib lurus".
- "Penyempitan jalan kanan" sering diprediksi sebagai "Hati-hati" atau "Tikungan ganda".
- "Akhir larangan menyalip" sering tertukar dengan "Akhir larangan menyalip truk".

Rambu-rambu tersebut memiliki bentuk dan warna yang mirip, dengan perbedaan hanya pada simbol kecil di tengah yang sulit terlihat pada gambar beresolusi rendah.

**Pengembangan selanjutnya.** Menambah epoch CNN, memperbesar resolusi input, menambah augmentasi, dan melakukan fine-tuning lebih banyak layer MobileNetV2.

## Live Demo
https://renitaayudhia156uap.streamlit.app/
