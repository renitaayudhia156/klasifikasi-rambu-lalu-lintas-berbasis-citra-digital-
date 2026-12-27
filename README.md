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

**Analisis:** (tulis dengan kata-katamu sendiri: model terbaik, penyebabnya, kelas yang sering tertukar)

## Live Demo
[(isi link Streamlit)](https://renitaayudhia156uap.streamlit.app/)
