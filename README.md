# Protokol Audit Fidelity Penjelasan Lokal pada Transisi Prediksi Turnover Karyawan

Source code karya akhir **Muhammad Ivan Darmawan**, Program Studi Informatika,
Universitas Pembangunan Jaya. Artikel terkait: RABIT, ID **8859**.

Repo ini memuat implementasi eksperimen XGBoost native, SMOTENC, dan bobot kelas,
audit SHAP–LIME, kontrol fitting LIME, serta analisis revisi. Notebook, modul ilmiah,
data, dan hasil yang disertakan disalin tanpa perubahan dari arsip penelitian penulis.
Asal dan SHA-256 setiap berkas tersebut dicatat pada [PROVENANCE.json](docs/PROVENANCE.json).

## Isi

| Berkas/folder | Kegunaan |
| --- | --- |
| `Notebook_4_Attrition_SHAP_LIME_10Fold.ipynb` | Implementasi awal eksperimen dan audit satu seed |
| `Notebook_5_Replikasi_Seed_Audit_SHAP_LIME.ipynb` | Replikasi lima seed pipeline: 42, 17, 73, 101, 2026 |
| `Notebook_6_Kontrol_LIME_dan_Analisis_Skor.ipynb` | Kontrol subset valid–acak dan analisis skor |
| `code/` | Modul pembaca arsip, agregasi, analisis, kontrol, dan ilustrasi |
| `data/dataset_source.csv` | Salinan dataset IBM HR sintetis yang dipakai eksperimen |
| `requirements.txt` | Versi paket utama sebagaimana tercatat dalam arsip penelitian |
| `results/` | Ringkasan hasil per seed, kontrol, dan agregasi |
| `revision/` | CSV/JSON audit revisi, skrip, dan dependensi sensitivitas |
| `figures/` | Ilustrasi hasil beserta data pembentuknya |
| `protocol/` dan `literature/` | Protokol analisis dan matriks telaah literatur |
| `docs/` | Dokumentasi arsip asal dan petunjuk mendapatkan keluaran lengkap |

## Membaca hasil tanpa mengulang eksperimen

Ekstrak atau clone repo, buka terminal pada folder utama, kemudian jalankan:

```bash
python scripts/lihat_hasil.py
```

Skrip ini hanya menggunakan pustaka standar Python. Angka dibaca dari CSV yang
disertakan; tidak ada pelatihan atau angka eksperimen baru. CSV juga dapat dibuka
langsung dengan aplikasi spreadsheet.

## Menjalankan penelitian

Gunakan Jupyter Notebook/JupyterLab atau Google Colab. Pertahankan ketiga notebook
dan folder `code/` pada susunan repo ini; jalankan notebook dari folder utama.
Dataset juga tertanam dalam notebook asli dan hash-nya sesuai salinan CSV di `data/`.

Lingkungan utama yang **tercatat pada arsip** adalah Python 3.13.16. Paket utama:

```bash
python -m pip install -r requirements.txt
```

Notebook menyediakan sel instalasi sendiri. Gunakan lingkungan terpisah untuk
sensitivitas revisi; arsip revisi mencatat Python 3.12.14 dan dependensi pada
`revision/requirements_sensitivitas.txt`. Versi asli dipertahankan untuk keterlacakan.
Instalasi seluruh versi dan pelatihan ulang penuh belum diuji saat penyusunan repo
ini; pemeriksaan paket yang dilakukan dijelaskan pada bagian verifikasi di bawah.

### Pelatihan ulang lima seed

1. Buka Notebook 5.
2. Ubah `USE_SAVED_RESULTS = True` menjadi `USE_SAVED_RESULTS = False`.
3. Tinjau lokasi keluaran, lalu jalankan sel berurutan.

Mode ini menghitung ulang pipeline dan audit XAI; prosesnya dapat memerlukan waktu
lama. Tidak diperlukan arsip model lama untuk memulai pelatihan ulang.
Notebook 4 menyediakan implementasi awal satu seed, bukan pengganti replikasi lima seed.

### Membaca hasil mentah tersimpan dan menjalankan kontrol

Mode bawaan Notebook 5 (`USE_SAVED_RESULTS=True`) dan Notebook 6 (`RUN_CONTROL=False`)
memerlukan **arsip run lengkap**. Ringkasan CSV pada repo ini bukan pengganti struktur
`per_seed/` dan `lime_control/` yang dicari notebook. Simpan ZIP lengkap di folder
utama repo. Loader notebook mengenali pola `Paket_Replikasi_Attrition_5Seed*.zip`.
Pada Colab, loader dapat meminta unggahan ZIP bila belum ditemukan.

Untuk menghitung kontrol Notebook 6 kembali, set `RUN_CONTROL=True`; gunakan model
dan arsip lengkap yang sesuai. Kontrol ini tidak melatih ulang classifier.
Lihat [petunjuk arsip run lengkap](docs/ARSIP_RUN_LENGKAP.md).

### Audit dan sensitivitas revisi

Setelah ZIP lengkap tersedia pada folder utama:

```bash
python revision/scripts/stats.py Paket_Replikasi_Attrition_5Seed_RABIT_8859.zip hasil_ringkasan
python revision/scripts/hybrid.py Paket_Replikasi_Attrition_5Seed_RABIT_8859.zip hasil_hybrid.csv
```

Untuk sensitivitas, gunakan lingkungan khusus revisi:

```bash
python -m pip install -r revision/requirements_sensitivitas.txt
python revision/scripts/sensitivity.py Paket_Replikasi_Attrition_5Seed_RABIT_8859.zip hasil_sensitivitas
```

Dokumentasi asli pada [revision/README.md](revision/README.md) menyebut nama dan hash
arsip sinkron sebelumnya. Jangan menyamakan hash tersebut dengan nama ZIP lain.
Identitas dua arsip yang digunakan untuk menyusun repo ini dicatat pada PROVENANCE.
Dokumen Word suplemen lama yang disebut README asli tidak disertakan dalam repo source
ini; berkas tersebut tetap ada pada ZIP lampiran asal. Naskah artikel terbaru disimpan
terpisah dari repo source code ini.

## Data dan batas interpretasi

Data merupakan benchmark sintetis **IBM HR Analytics Employee Attrition & Performance**
yang didistribusikan oleh `pavansubhasht` di Kaggle:
<https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset>.
Salinan yang dipakai berisi 1.470 baris, 35 kolom, dan 237 label Attrition=Yes.
EmployeeNumber dipakai sebagai pengenal pasangan baris benchmark.
Lima seed menggunakan dataset yang sama; bukan lima kohort independen.
Lisensi data dan ketentuan sumber tetap mengikuti pemilik sumber. Repo ini tidak
menetapkan lisensi baru bagi dataset atau karya pihak lain.

Delta error titik LIME dihitung sebagai target dikurangi native. Nilai positif
menunjukkan error target lebih besar. Besaran ini bukan kenaikan F2 atau recall.
Fidelity surrogate, agreement SHAP–LIME, repeatability, dan respons perturbasi
mengukur aspek yang berbeda. Hasil tidak membuktikan atribusi kausal atau manfaat
intervensi retensi. Pemeriksaan sensitivitas revisi seed 42 terbatas pada sampel
kasus terpilih. Eksperimen hiperparameter tetap dan matched cohort tidak ditambahkan
melalui penyusunan repo ini.

## Verifikasi penyusunan repo

Pemeriksaan yang dilakukan: kesamaan SHA-256 seluruh berkas salinan dengan arsip
asal; kesamaan dataset pada lima seed; bentuk dan label dataset; pembacaan JSON
notebook dan sintaks Python; serta eksekusi skrip pembaca ringkasan. Tidak dilakukan
pelatihan ulang, pemuatan model terserialisasi, atau eksperimen sensitivitas baru.

## Unggah ke GitHub dan penyerahan karya akhir

Nama repo yang disarankan: `audit-fidelity-turnover-karyawan`.
Ekstrak paket ini, lalu unggah **isi foldernya**, agar README dan notebook tampak
langsung pada halaman utama repo. Jangan hanya mengunggah ZIP sebagai satu-satunya
isi repo. Pilih akses repo sesuai ketentuan kampus; pastikan dosen/penguji dapat
membukanya. Cantumkan URL repo yang benar-benar sudah dibuat pada penyerahan MyUPJ.

Arsip run lengkap berukuran sekitar 280 MB. Bila akan didistribusikan, gunakan
lampiran GitHub Release atau penyimpanan yang dapat diakses penguji; jangan masukkan
arsip besar itu sebagai file biasa dalam riwayat Git. Tautan unduh publik belum
ditetapkan dalam paket ini. File administrasi dan korespondensi jurnal dikelola
terpisah dari source code.
