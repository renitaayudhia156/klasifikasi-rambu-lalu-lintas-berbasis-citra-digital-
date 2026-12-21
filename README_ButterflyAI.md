# ButterflyAI -- Butterfly Species Classification

Aplikasi klasifikasi spesies kupu-kupu berbasis *Deep Learning* yang
membandingkan **Custom Convolutional Neural Network (CNN)** dan
**MobileNetV2**. Aplikasi dirancang untuk mengenali gambar kupu-kupu,
menampilkan hasil prediksi, serta membantu pengguna memahami area gambar
yang berpengaruh terhadap prediksi melalui visualisasi **Grad-CAM**.

> **Status proyek:** Pengembangan\
> **Kategori:** Nature\
> **Jenis data:** Image Data\
> **Framework:** TensorFlow/Keras dan Streamlit

## Daftar Isi

-   [Latar Belakang](#latar-belakang)
-   [Tujuan](#tujuan)
-   [Dataset](#dataset)
-   [Metode dan Model](#metode-dan-model)
-   [Fitur Aplikasi](#fitur-aplikasi)
-   [Struktur Proyek](#struktur-proyek)
-   [Persiapan Lingkungan](#persiapan-lingkungan)
-   [Menjalankan Aplikasi](#menjalankan-aplikasi)
-   [Pelatihan dan Evaluasi Model](#pelatihan-dan-evaluasi-model)
-   [Evaluasi](#evaluasi)
-   [Teknologi](#teknologi)
-   [Batasan](#batasan)
-   [Pengembang](#pengembang)

## Latar Belakang

Kupu-kupu memiliki beragam spesies dengan pola, warna, dan bentuk sayap
yang dapat terlihat mirip. Identifikasi secara manual dapat membutuhkan
pengetahuan khusus. Proyek ini mengembangkan aplikasi berbasis web yang
menggunakan *Deep Learning* untuk membantu mengklasifikasikan gambar
kupu-kupu ke dalam kategori yang tersedia pada dataset.

Proyek ini juga membandingkan model CNN yang dibangun dari awal dengan
MobileNetV2 yang menggunakan pendekatan *transfer learning*. Hasil
perbandingan digunakan untuk melihat kemampuan kedua pendekatan pada
tugas klasifikasi gambar.

## Tujuan

1.  Membangun model klasifikasi gambar kupu-kupu menggunakan Custom CNN.
2.  Menerapkan MobileNetV2 dengan *transfer learning*.
3.  Membandingkan performa kedua model menggunakan metrik evaluasi
    klasifikasi.
4.  Mengintegrasikan model ke aplikasi web menggunakan Streamlit.
5.  Menyediakan visualisasi Grad-CAM sebagai dukungan interpretasi
    prediksi model.

## Dataset

Dataset yang direncanakan untuk proyek ini adalah **Butterfly Image
Classification** dari Kaggle.

-   Sumber:
    https://www.kaggle.com/datasets/phucthaiv02/butterfly-image-classification
-   Jumlah gambar berlabel yang dilaporkan pada sumber dataset: 6.499
    gambar.
-   Jumlah kategori yang dilaporkan: 75 kelas.
-   Tugas: klasifikasi multi-kelas gambar kupu-kupu.

Jumlah dan struktur dataset harus diverifikasi kembali setelah dataset
diunduh. Folder test dari sumber dataset dapat memiliki label yang
berbeda atau tidak tersedia; karena itu, evaluasi utama proyek
menggunakan pembagian data berlabel yang disiapkan secara terkontrol.

### Pembagian Data

Rancangan awal pembagian data:

  ------------------------------------------------------------------------
  Bagian                                    Proporsi Keterangan
  --------------------- ---------------------------- ---------------------
  Training                                       70% Melatih parameter
                                                     model

  Validation                                     15% Memantau proses
                                                     pelatihan dan memilih
                                                     konfigurasi

  Testing                                        15% Evaluasi akhir pada
                                                     data yang tidak
                                                     digunakan saat
                                                     pelatihan
  ------------------------------------------------------------------------

Pembagian dilakukan secara *stratified* agar proporsi kelas terjaga.
Pemeriksaan duplikasi dan potensi kebocoran data dilakukan sebelum
pelatihan. Augmentasi hanya diterapkan pada data training.

## Metode dan Model

### 1. Custom CNN

Custom CNN dibangun dari awal. Arsitektur dapat mencakup lapisan
konvolusi, aktivasi ReLU, *batch normalization*, *max pooling*,
*dropout*, *global average pooling*, dan lapisan klasifikasi Softmax.

### 2. MobileNetV2

MobileNetV2 menggunakan bobot pralatih ImageNet sebagai dasar *transfer
learning*. Bagian klasifikasi awal disesuaikan dengan jumlah kelas
dataset. Tahap pelatihan dapat dilakukan dengan membekukan *backbone*
terlebih dahulu, kemudian melakukan *fine-tuning* secara terkontrol jika
diperlukan.

### Evaluasi

Kedua model dievaluasi menggunakan data testing yang sama. Metrik yang
direncanakan:

-   Accuracy
-   Macro Precision
-   Macro Recall
-   Macro F1-score
-   Confusion Matrix
-   Waktu pelatihan
-   Waktu inferensi

Nilai hasil eksperimen akan dicantumkan setelah pelatihan dan evaluasi
selesai. README ini tidak menetapkan nilai akurasi sebelum pengujian
dilakukan.

## Fitur Aplikasi

Fitur yang direncanakan atau dikembangkan:

1.  **Dashboard** -- ringkasan dataset dan informasi model.
2.  **Image Classification** -- unggah gambar kupu-kupu dan jalankan
    prediksi.
3.  **Model Selection** -- memilih Custom CNN atau MobileNetV2.
4.  **Top-5 Prediction** -- menampilkan lima kelas dengan skor prediksi
    tertinggi, jika didukung implementasi model.
5.  **Model Comparison** -- membandingkan metrik kedua model.
6.  **Evaluation** -- menampilkan confusion matrix dan grafik evaluasi.
7.  **Grad-CAM** -- menampilkan area citra yang berkontribusi terhadap
    prediksi.
8.  **Butterfly Encyclopedia** -- menampilkan daftar kelas dan informasi
    yang tersedia pada dataset.

Ketersediaan fitur mengikuti versi aplikasi yang benar-benar sudah
diimplementasikan.

## Struktur Proyek

Contoh struktur direktori yang disarankan:

``` text
ButterflyAI/
├── app.py
├── requirements.txt
├── README.md
├── notebooks/
│   ├── 01_dataset_exploration.ipynb
│   ├── 02_custom_cnn.ipynb
│   └── 03_mobilenetv2.ipynb
├── src/
│   ├── preprocessing.py
│   ├── prediction.py
│   └── gradcam.py
├── models/
│   ├── custom_cnn.keras
│   └── mobilenetv2.keras
├── artifacts/
│   ├── class_names.json
│   └── evaluation/
├── data/
│   └── README.md
└── assets/
    └── screenshots/
```

Folder `data/` dapat dibiarkan tanpa file dataset berukuran besar.
Sertakan petunjuk sumber dan cara memperoleh dataset pada
`data/README.md`. Sesuaikan struktur ini dengan file yang benar-benar
digunakan dalam repository.

## Persiapan Lingkungan

Disarankan menggunakan Python 3.10 atau versi yang kompatibel dengan
versi TensorFlow yang dipilih.

### 1. Clone repository

``` bash
git clone https://github.com/USERNAME/ButterflyAI.git
cd ButterflyAI
```

Ganti `USERNAME` dengan nama akun GitHub dan sesuaikan nama repository.

### 2. Buat virtual environment

Windows:

``` bash
python -m venv .venv
.venv\Scripts\activate
```

Linux/macOS:

``` bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Instal dependensi

``` bash
pip install -r requirements.txt
```

Pastikan `requirements.txt` berisi versi library yang sesuai dengan
lingkungan pengembangan, khususnya TensorFlow, Streamlit, NumPy, Pillow,
Matplotlib, Pandas, dan Scikit-learn.

## Menjalankan Aplikasi

Jalankan perintah berikut dari direktori utama proyek:

``` bash
streamlit run app.py
```

Streamlit akan menampilkan alamat lokal pada terminal, biasanya:

``` text
http://localhost:8501
```

Buka alamat tersebut melalui browser.

## Pelatihan dan Evaluasi Model

Pelatihan model dilakukan melalui notebook pada folder `notebooks/` atau
skrip pelatihan yang disediakan dalam repository.

Urutan umum:

1.  Unduh dataset dari sumber yang dicantumkan.
2.  Periksa file gambar, label, distribusi kelas, dan duplikasi.
3.  Bagi data menjadi training, validation, dan testing.
4.  Lakukan preprocessing dan augmentasi pada data training.
5.  Latih Custom CNN.
6.  Latih MobileNetV2.
7.  Evaluasi kedua model menggunakan test set yang sama.
8.  Simpan model, nama kelas, dan hasil evaluasi untuk digunakan
    aplikasi.

Jangan melatih ulang model setiap kali aplikasi Streamlit dibuka.
Aplikasi sebaiknya memuat artefak model yang sudah disimpan.

## Evaluasi

Hasil evaluasi akhir dapat dicatat pada tabel berikut setelah eksperimen
selesai.

  Metrik              Custom CNN   MobileNetV2
  ----------------- ------------ -------------
  Accuracy                    \-            \-
  Macro Precision             \-            \-
  Macro Recall                \-            \-
  Macro F1-score              \-            \-
  Training Time               \-            \-
  Inference Time              \-            \-

Tanda `-` merupakan tempat pengisian hasil aktual, bukan nilai hasil
pengujian. Sertakan confusion matrix dan grafik pelatihan pada folder
`artifacts/evaluation/` atau folder hasil yang digunakan.

## Teknologi

-   Python
-   TensorFlow / Keras
-   Custom Convolutional Neural Network (CNN)
-   MobileNetV2
-   Streamlit
-   NumPy
-   Pandas
-   Scikit-learn
-   Matplotlib
-   Pillow
-   Grad-CAM

## Batasan

-   Model hanya memprediksi kelas yang tersedia pada dataset pelatihan.
-   Prediksi tidak menjamin identifikasi spesies secara ilmiah atau
    pengganti pemeriksaan ahli.
-   Performa dapat dipengaruhi kualitas gambar, pencahayaan, sudut
    pengambilan, latar belakang, dan kemiripan antarspesies.
-   Dataset yang digunakan berisi kategori sesuai sumbernya; hasil tidak
    otomatis mewakili seluruh spesies kupu-kupu di dunia atau spesies
    yang ditemukan di Indonesia.
-   Skor prediksi model bukan jaminan probabilitas kebenaran
    identifikasi di dunia nyata.

## Pengembang

**Nama:** \[Nama Mahasiswa\]\
**Program Studi:** Informatika\
**Institusi:** Universitas Muhammadiyah Malang\
**Mata Praktikum:** Machine Learning -- Final Exam\
**Tahun:** 2026

------------------------------------------------------------------------

## Lisensi dan Atribusi

Cantumkan atribusi dan ketentuan penggunaan dataset sesuai lisensi yang
ditetapkan oleh pemilik dataset di Kaggle. Kode proyek ini dan dataset
merupakan komponen yang berbeda; penggunaan dataset harus mengikuti
ketentuan sumber aslinya.
