# Lampiran revisi RABIT 8859

Lampiran ini mendampingi artikel Protokol Audit Fidelity Penjelasan Lokal pada Transisi Prediksi Turnover Karyawan dan tanggapan terhadap kedua penelaah.

## Sumber dan integritas

Arsip lengkap pendamping adalah `Paket_Replikasi_Attrition_5Seed_Sinkron_RABIT.zip`, versi sinkronisasi 13 November 2026. SHA-256:

```text
27f7151166e20f2861ed17d9c74c6f9e544ca36fb7474775aea1f5c19f73d2cd
```

Arsip lengkap didistribusikan sebagai berkas terpisah. Arsip tersebut menyediakan data benchmark sintetis, Notebook 4–6, model tersimpan, konfigurasi, prediksi, audit lima seed, dan metadata lingkungan acuan. Gunakan perintah `sha256sum Paket_Replikasi_Attrition_5Seed_Sinkron_RABIT.zip` atau `Get-FileHash Paket_Replikasi_Attrition_5Seed_Sinkron_RABIT.zip -Algorithm SHA256` untuk mencocokkan isinya. Gunakan arsip hanya bila hash cocok.

## Pemeriksaan yang dapat dibaca langsung

- Audit_ID_OOF dan Audit_Background_SHAP berisi jumlah prediksi, ID unik, pemeriksaan fold, serta komposisi background. ID merujuk baris benchmark sintetis.
- Performa_OOF_per_Seed dan Prediksi_OOF memuat hasil tiap seed, termasuk TP, FP, TN, FN, precision, recall, F2, dan AP.
- Audit_Ukuran_Bobot_LIME memuat jumlah baris, bobot, ukuran efektif, serta proporsi baris yang gagal aturan dalam subset acak. Perturbasi_Evaluasi_Valid memuat jumlah baris evaluasi yang lolos per individu dan seed pipeline.
- Kontrol_Transisi_Antarmodel_per_Seed, Kontrol_Transisi_Valid_Acak_per_Seed, dan Error_dan_Skala_Perturbasi_Valid memisahkan delta antarmodel, kontras valid–acak, dan penyebut normalisasi.
- Sensitivitas_SHAP_dan_Signed_Overlap menjabarkan k = 3, 5, 10 dan tiga aturan donor. Bootstrap_Kondisional_per_Seed memuat interval persentil 95% dari 2.000 resampling individu pada setiap kelompok dengan minimal lima kasus. Interval hanya berlaku untuk prediksi OOF tersimpan pada seed terkait.
- Korelasi_Alternatif memuat Spearman perubahan skor pada observasi asli terhadap perubahan MAE pada perturbasi evaluasi baru, untuk LIME standar.
- Sampel_Sensitivitas_Seed42 mengidentifikasi 10 kasus FN→TP yang diundi per pembanding. Total 19 individu unik dan 39 pasangan individu–model. Sensitivitas_Anggaran_LIME, Sensitivitas_Background_SHAP, dan Kontrol_Acak_Berulang_Seed42 memuat rincian pemeriksaan. Ringkasan_Sensitivitas_Seed42 mencatat metrik serta kecocokan numerik terhadap hasil acuan.
- Matriks_Rujukan_Tabel_1 mencantumkan lokasi sumber untuk perbandingan literatur. Suplemen audit awal disertakan untuk rujukan skema, tabel, dan hasil eksperimen sebelumnya.

## Menghitung ulang

Untuk menghitung ulang ringkasan dan memeriksa integritas prediksi, gunakan Python dengan numpy, pandas, dan scipy:

```text
python scripts/stats.py Paket_Replikasi_Attrition_5Seed_Sinkron_RABIT.zip hasil_ringkasan
```

Untuk menjalankan kembali sensitivitas seed 42, gunakan arsip lengkap yang telah diverifikasi. Pemeriksaan tambahan dijalankan pada Python 3.12.14 dengan versi inti tercatat dalam Ringkasan_Sensitivitas_Seed42.json dan requirements_sensitivitas.txt. Pengujian memakai model tersimpan dan tidak melatih ulang classifier.

```text
python -m pip install -r requirements_sensitivitas.txt
python scripts/sensitivity.py Paket_Replikasi_Attrition_5Seed_Sinkron_RABIT.zip hasil_sensitivitas
```

Skrip membandingkan baseline 5.000 perturbasi dan background awal dengan keluaran arsip sebelum menerima hasil. Anggaran 1.000 dan 2.500 memakai seed LIME yang sama dengan baseline, dengan neighborhood dibangkitkan kembali pada tiap anggaran. Background 50 menggunakan 50 baris pertama dari undian asli. Background 100 acak ulang diambil dari fold latih yang sama. Untuk kontrol, tiga subset acak baru mempertahankan observasi asli dan jumlah baris subset valid. Rerata ditampilkan per model dan per undian pada sampel seed 42. Pemeriksaan terbatas ini tidak mengestimasi konvergensi LIME atau performa pada data independen.


## Pemeriksaan tambahan pada versi revisi final

- Proporsi_Hybrid_SHAP.csv memuat jumlah hybrid yang lolos aturan per individu, seed, model dan k. Kolom ranked memakai 100 donor per peringkat SHAP. Kolom random menjumlahkan 20 peringkat acak per individu dan jumlah fitur yang sama dengan peringkat utama. Berkas metrics.csv dan donor_mask_audit.csv dibaca langsung dari arsip lengkap.
- Delta_Anggaran_LIME_Seed42.csv merangkum ΔE berpasangan (target − native) pada tiga anggaran. Tiap pembanding memakai 10 individu dan 20 fitting per individu. Periksa hasil terhadap Sampel_Sensitivitas_Seed42.csv dan Sensitivitas_Anggaran_LIME.csv.
- Jalankan `python scripts/hybrid.py Paket_Replikasi_Attrition_5Seed_Sinkron_RABIT.zip Proporsi_Hybrid_SHAP.csv` untuk menghitung ulang proporsi hybrid tanpa melatih model.
