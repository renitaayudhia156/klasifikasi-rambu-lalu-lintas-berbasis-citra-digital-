Implementasi CNN dan MobileNetV2 untuk Klasifikasi Rambu Lalu Lintas Berbasis Citra Digital dengan Visualisasi Grad-CAM
1. Deskripsi Proyek

Latar belakang. Rambu lalu lintas menyampaikan aturan dan peringatan penting bagi pengguna jalan. Pengenalan rambu secara otomatis dapat mendukung sistem bantuan pengemudi, tetapi hasilnya perlu bisa diperiksa, bukan hanya dipercaya.

Tujuan.

Membangun model CNN dan MobileNetV2 untuk mengklasifikasikan 43 jenis rambu.
Membandingkan performa kedua model dan gabungannya (ensemble).
Menampilkan bagian citra yang memengaruhi prediksi dengan Grad-CAM.
Menyajikan model dalam bentuk aplikasi web.

Dataset. GTSRB - German Traffic Sign Recognition Benchmark (Kaggle). Data latih dibatasi maksimal 500 citra per kelas, pembagian latih dan validasi dilakukan per track, dan pengujian memakai set uji resmi.

2. Instalasi
bash
git clone https://github.com/USERNAME/klasifikasi-rambu.git
cd klasifikasi-rambu
python -m venv .venv
.venv\Scripts\activate          # Mac/Linux: source .venv/bin/activate

Aplikasi Streamlit:

bash
pip install -r requirements.txt
streamlit run app.py

Aplikasi web Flask (salin folder models dan hasil ke dalam rambu-web lebih dulu):

bash
cd rambu-web
pip install -r requirements.txt
python app.py                   # buka http://localhost:7860
3. Deskripsi Model
Model	Penjelasan
CNN	Dilatih dari awal: 4 blok Conv, BatchNorm, ReLU, lalu Global Average Pooling dan Dropout
MobileNetV2	Transfer learning dari ImageNet, lalu fine-tuning 30 layer terakhir
Gabungan	Rata-rata probabilitas CNN dan MobileNetV2

Citra masukan berukuran 96 x 96 piksel. Augmentasi: rotasi, zoom, translasi, kontras, dan kecerahan, tanpa flip. Hyperparameter CNN (learning rate dan dropout) dipilih berdasarkan data validasi.

4. Hasil dan Analisis
Model	Accuracy	Precision	Recall	F1 (macro)
CNN	...	...	...	...
MobileNetV2	...	...	...	...
Gabungan	...	...	...	...

Perbandingan model Kurva CNN Kurva MobileNetV2 Confusion matrix CNN Confusion matrix MobileNetV2 Contoh Grad-CAM

Analisis.

Model terbaik: ...
Kemungkinan penyebabnya: ...
Kelas yang paling sering tertukar: ...
Yang terlihat pada Grad-CAM: ...

Keterbatasan. Data hanya rambu Jerman, sistem hanya melakukan klasifikasi (bukan deteksi lokasi rambu), dan gambar yang bukan rambu tetap dimasukkan ke salah satu kelas.

5. Live Demo

Link: (isi link Streamlit)
