# Replikasi audit transisi attrition — sinkronisasi RABIT, 13 November 2026
Muhammad Ivan Darmawan, Program Studi Informatika, Fakultas Teknologi dan Desain, Universitas Pembangunan Jaya.


## Naskah dan suplemen untuk versi ini
- Artikel utama: `articles/Artikel_RABIT_Ivan_Final_Sinkron.docx`.
- Suplemen: `articles/Suplemen_Audit_Attrition_5Seed.docx`. Nomor pada Tabel G1 mengikuti daftar pustaka artikel.
- Notebook 4–6, kode, konfigurasi, data, prediksi, dan keluaran audit tetap berasal dari run arsip. Pembaruan ini menyelaraskan dokumen dan catatan literatur, tanpa pelatihan baru.
- `validation/submission_sync_20261113.json` mencatat pemeriksaan dokumen versi ini. Laporan pemeriksaan sebelumnya adalah arsip; nama dokumen dan nomor tabel di sana dapat mengikuti versi lama.
- Log Windows seed 42 adalah pemeriksaan satu seed. Tabel artikel yang berlabel ringkasan lima seed tetap memakai lima run arsip.

## Hasil yang benar-benar dijalankan
Seed 42 adalah run lengkap awal yang disimpan sebelumnya. Empat run tambahan (17, 73, 101, 2026) dijalankan penuh dengan fungsi Notebook 4 dan lingkungan numerik yang sama. Kelima run masing-masing mempunyai 10 fold prediksi, 10 fold audit, 1.470 observasi OOF, dan 237 kasus positif dengan 20 seed fitting LIME per model. Manifest cocok pada seluruh desain dan versi, kecuali seed pipeline.

Pemeriksaan arsip pada lingkungan acuan seed 42 melatih ulang seluruh fold dan menghasilkan probabilitas, keputusan, dan ambang identik. Refit seed LIME 0 pada satu individu positif di setiap fold dan ketiga classifier cocok hingga 4,44e-16 pada koefisien. Pemeriksaan awal tersebut diperluas dalam kontrol terbaru: seluruh 237 × 20 fitting pada tiga model direkonstruksi dan koefisien surrogate full/valid diperiksa secara numerik.

Pada FN→TP, rata-rata delta error titik LIME per seed selalu positif pada kedua pembanding. SMOTENC: mean dari lima mean = +0,071751; SD antar-seed = 0,019803; rentang +0,048276 sampai +0,100799. Bobot kelas: +0,027196; SD 0,004522; rentang +0,019643 sampai +0,031399. Excess response SHAP valid pada FN→TP juga meningkat di 5/5 run (mean delta +0,111367 dan +0,102341). Ukuran tersebut menunjukkan respons terhadap penggantian fitur, bukan ketepatan atribusi atau fidelity surrogate.

Agreement Jaccard seluruh kasus positif berubah arah antar-seed; kedua pembanding meningkat dalam 3/5 run. MAE fidelity LIME pada neighborhood valid lebih tinggi di 5/5 run keduanya. Bobot kelas mempunyai R² relatif lebih tinggi sekaligus MAE absolut lebih tinggi di 5/5 run. Jangan memilih satu ukuran untuk menyatakan seluruh penjelasan lebih baik.

TP→FN SMOTENC hanya 3–9 individu per seed. Bobot kelas mempunyai satu TP→FN di seed 42 dan nol di empat replikasi tambahan. Kelompok kosong tidak diberi delta nol; mean dan SD dihitung hanya pada seed yang memiliki kelompok. Untuk bobot kelas TP→FN, hanya satu mean tersedia dan SD tidak dihitung.

## Struktur
- `per_seed/seed_N/`: seluruh hasil review lengkap, manifest, dataset, keputusan OOF, training/tuning, model, background/donor, SHAP, koefisien LIME, audit domain/fidelity, dan ringkasan kondisional. Cache restart yang besar tidak disertakan; fungsi dapat menghitung ulang cache.
- `aggregate/`: hasil per seed, ringkasan mean/SD/rentang, delta transisi, serta dukungan donor dan pasangan finite.
- `validation/`: pemeriksaan kelengkapan, replay lingkungan, Notebook 5, dan konsistensi SHAP.
- `protocol/replication_protocol.json`: keputusan seed yang dicatat sebelum melihat replikasi tambahan; ini catatan protokol lokal, bukan preregistrasi publik.
- `literature/`: matriks pembeda dan sumber primer yang sinkron dengan Tabel 1 artikel dan Tabel G1 suplemen.
- `Notebook_5_Replikasi_Seed_Audit_SHAP_LIME.ipynb`: notebook mandiri berisi dataset dan fungsi eksperimen asli.
- `code/Notebook_4_Attrition_SHAP_LIME_10Fold.ipynb`: sumber eksperimen acuan; `code/collect_replications.py`: agregator tambahan.
- `requirements.txt`: paket numerik hasil artikel; Python yang dipakai adalah 3.13.16.

## Memakai notebook
Buka Notebook 5 dan jalankan sel dari atas. Mode bawaan `USE_SAVED_RESULTS=True` mencari folder hasil atau ZIP paket ini secara otomatis. Jika belum tersedia di Colab, notebook membuka dialog upload: pilih `Paket_Replikasi_Attrition_5Seed_Sinkron_RABIT.zip`. ZIP diekstrak otomatis ke folder sementara yang dapat dikenali lagi, lalu kelima seed diperiksa dan diagregasi tanpa melatih ulang classifier. File IPYNB saja tidak memuat seluruh hasil tersimpan. Hasil agregasi tersimpan di `attrition_notebook5_runs/aggregate`.

Untuk menghitung ulang dari awal, gunakan Python 3.13.16, jalankan sel instalasi dan restart kernel bila diperlukan, lalu ubah `USE_SAVED_RESULTS=False`. Kode menjalankan lima seed secara berurutan dengan checkpoint per fold/individu/seed LIME. Konfigurasi di luar seed pipeline tidak boleh diubah jika hendak menyebutnya replikasi desain artikel. Runtime berbeda menghasilkan identitas run berbeda. Notebook diserahkan tanpa output eksekusi buatan; mode pembaca dan agregatornya telah diuji pada lima hasil nyata.

## Interpretasi audit
Additivity SHAP: pemeriksaan bahwa baseline + jumlah kontribusi merekonstruksi skor model, toleransi 1e-5. CSV menggunakan representasi float32 pada skor; selisih penghitungan ulang terhadap error tersimpan berada di bawah 3e-8. Ini konsistensi hitungan, bukan ground truth atribusi.

Excess response SHAP: mean perubahan absolut skor setelah top-k fitur diganti bersama dengan donor asli, dikurangi kontrol ranking acak dengan jumlah fitur setara. Audit utama top-5 memakai hybrid yang lolos aturan; semua pasangan pada kelompok nonkosong mempunyai nilai finite. Dukungan donor dapat serendah satu. Sensitivitas donor terdekat dapat kosong pada satu individu; nilai tak tersedia tidak dipaksa menjadi nol.

Fidelity LIME: R²/MAE berbobot pada 5.000 perturbasi evaluasi baru, yang tidak dipakai fitting surrogate; juga error absolut di individu asli. Repeatability memakai 20 seed fitting pada classifier tetap. Agreement merupakan kesamaan ranking antarmetode, bukan kebenaran atribusi.

## Batas bukti
Semua seed memakai orang yang sama: 1.470 individu, 237 positif. Lima seed bukan lima dataset independen; 1.185 audit positif bukan 1.185 orang baru. Ringkasan antar-seed deskriptif, tanpa p-value atau CI populasi. Seed pipeline mengubah pembagian luar/dalam, sampling, reference data, dan neighborhood evaluasi bersama-sama. Dataset IBM bersifat sintetis/fiktif; belum ada validasi HR eksternal, ground truth atribusi, atau penilaian pengguna. Tuning terpisah belum mengisolasi efek kausal sampling.

## Perbaikan lokasi hasil
Setup Notebook 5 diperbaiki untuk menangani folder hasil yang belum diekstrak, nama ZIP dengan suffix browser, dan runtime Colab baru. Dataset, fungsi eksperimen, parameter, keputusan OOF, serta seluruh nilai hasil penelitian tetap sama. Uji cold extraction dan agregasi lengkap menghasilkan tabel yang sama dengan paket sebelumnya.


## Penguatan kontrol LIME dan analisis skor — Notebook 6
Kontrol telah dijalankan penuh pada kelima seed, tanpa melatih ulang classifier atau mengubah prediksi/tuning awal. Untuk setiap pasangan individu–fitting seed, subset acak mempertahankan observasi asli dan berisi jumlah baris persis sama dengan subset valid (1.247–1.408 dari 5.000). Sisa baris dipilih tanpa penggantian; seed seleksi serta hash indeks dicatat. Ketiga model memakai indeks acak yang sama. Jumlah bobot kernel dan Neff dicatat tetapi tidak dipaksa sama.

Valid dibanding acak setara menurunkan mean error titik pada 5/5 seed semua classifier: native −0,014641; SMOTENC −0,014820; bobot kelas −0,009171. MAE dan NMAE pada evaluasi valid juga menurun 5/5. Jaccard justru turun 5/5; repeatability menurun 5/5 pada native/bobot kelas dan campuran pada SMOTENC. Acak terhadap full juga menurunkan error titik dan repeatability pada 5/5; sebagian perubahan lama berkaitan dengan anggaran sampel. Kontrol jumlah baris tidak mengisolasi efek kausal validitas karena komposisi, bobot kernel, dan pengaruh regularisasi dapat berbeda.

Delta error titik relatif memakai simpangan baku berbobot skor classifier di neighborhood evaluasi valid. Pada FN→TP, arah kenaikan setelah normalisasi bertahan pada 5/5 seed SMOTENC (mean +0,238871), tetapi hanya 4/5 pada bobot kelas (mean +0,011637; rentang −0,024779 sampai +0,032004). Korelasi Spearman delta skor–delta error dihitung per seed tanpa p-value; mean rho FN→TP ialah 0,433892 dan 0,285249 untuk error titik absolut. Hasil korelasi, bin skor native tetap, serta normalisasi bersifat eksploratif dan tidak menyatakan sebab-akibat.

Dua ilustrasi seed 42 SMOTENC dipilih paling dekat median delta error kelompok: ID 1319 FN→TP dan ID 1569 TP→FN. Prediksi classifier, prediksi surrogate rata-rata, rata-rata error absolut 20 fitting, error absolut surrogate rata-rata, intercept, dan kontribusi fitur ditampilkan terpisah. Contoh tidak menjadi bukti representativitas atau kausalitas HR.

### Berkas tambahan
- `Notebook_6_Kontrol_LIME_dan_Analisis_Skor.ipynb`: notebook mandiri dengan fungsi/dataset dasar; mode baca `RUN_CONTROL=False` menjadi bawaan. Jalankan dari atas dan pilih ZIP terbaru ini bila diminta di Colab. Hasil disimpan di `attrition_notebook6_results/aggregate` dan `illustrations`.
- `lime_control/seed_N/`: manifest, coverage, metrik per individu dan per fitting, koefisien semua kondisi, serta audit seleksi. Checkpoint `fit_seed_NN.npz` dan cache evaluasi restart tidak disertakan; keduanya dapat dibuat kembali dari seed/fungsi yang tersedia. Koefisien final, metrik, hash, dan tabel ilmiah disertakan.
- `lime_control_aggregate/`: hasil lima seed, delta berpasangan, normalisasi, korelasi, bin skor, serta validation.json.
- `illustrations/`: figur ilmiah, kontribusi 30 fitur, tabel skor/surrogate/error, dan aturan pemilihan kasus.
- `protocol/lime_control_protocol.json`: catatan keputusan lokal sebelum output kontrol; bukan preregistrasi publik.
- `code/control_core.py`, `analysis_core.py`, `illustrations.py`, `bundle_loader.py`: sumber fungsi tambahan yang sama dengan Notebook 6.
- `articles/`: artikel utama dengan hasil lima seed dan suplemen dengan rincian seed 42/sensitivitas.
- `validation/lime_control_*`: pemeriksaan solver Ridge independen (45 surrogate, selisih maksimum 1,57e-14), identitas fidelity (213.300 baris), eksekusi notebook baca seluruh tabel, pemeriksaan dokumen, dan integritas berkas sumber.

### Rekonstruksi numerik dan identitas hash
Seluruh koefisien surrogate full/valid dan metrik asli cocok pada toleransi 1e-7; selisih koefisien maksimum 1,08e-15. Hash byte inverse fitting cocok pada 18.960 pasangan empat seed baru. Pada 4.740 pasangan seed 42, hash byte berbeda sementara koefisien, jumlah valid, aturan domain, dan metrik cocok secara numerik. Raw inverse awal seed 42 tidak tersedia dalam arsip; hasil dinyatakan sebagai replay numerik dan tidak diklaim bit-identik. Semua `per_seed` asli tetap disertakan tanpa perubahan.

Mode baca Notebook 6 tidak menerima ZIP lama tanpa hasil kontrol sebagai paket lengkap. Untuk menghitung kontrol dari sumber hasil dasar, set `RUN_CONTROL=True`, gunakan Python 3.13.16 beserta versi requirements, lalu jalankan dari atas. Model terserialisasi harus berasal dari paket penelitian ini. Perhitungan kontrol tetap memakai classifier tersimpan; pelatihan ulang keseluruhan eksperimen dasar memakai Notebook 5.

Artikel tetap audit internal benchmark sintetis. Lima seed bukan validasi eksternal atau lima dataset independen. Belum ada dataset HR independen dalam hasil ini.

## Penguatan kontrol transisi — 14 Oktober 2026
Notebook 6 kini menghasilkan kontrol pada kelompok FN→TP/TP→FN yang dibekukan berdasarkan keputusan OOF ambang 0,5. Tidak ada classifier atau surrogate baru yang dilatih untuk penguatan agregasi ini. Fitting full, acak setara, dan valid memakai kelompok individu yang sama pada setiap seed.

Pada FN→TP, delta E absolut target–native tetap positif pada 5/5 seed dalam tiga kondisi: SMOTENC +0,071751 / +0,057953 / +0,050383 dan bobot kelas +0,027196 / +0,025091 / +0,021279 (full/acak/valid). Delta E/σw pada valid ialah +0,153881 (5/5 positif) dan +0,000813 (4/5 positif; SD 0,015616); magnitude ternormalisasi bobot kelas lebih lemah. MAE/NMAE neighborhood valid tetap meningkat antarmodel dalam FN→TP pada 5/5 seed.

Valid − acak pada classifier tetap dalam FN→TP menurunkan E pada 5/5 seed: kelompok SMOTENC native −0,005765 dan SMOTENC −0,013335; kelompok bobot kelas native −0,004337 dan bobot kelas −0,008149. Penurunan dalam model tidak menghapus delta error antarmodel. Relatif (%) memakai mean error acuan pada seed dan kelompok yang sama; kelompok kosong tidak diberi nol.

Native pada ambang F2 memiliki mean F2 tertinggi, lebih tinggi pada 5/5 seed terhadap kedua target. Dibanding SMOTENC, native mean TP −3,0, FP −88,2, alert −91,2, dan F2 +0,027045. Keunggulan ini deskriptif pada kebijakan yang diuji, bukan uji signifikansi pemenang atau manfaat biaya universal.

Berkas baru: `code/transition_controls.py`, lima CSV `transition_controls_*`, `operating_point_paired_deltas.csv`, protokol agregasi, dan matriks literatur dengan bagian sumber primer yang ditelaah. Notebook 6 memuat fungsi tersebut dan memperlihatkan tabel FN→TP serta selisih operating point per seed dalam mode baca. Artikel utama hanya satu versi kanonis pada `articles/Artikel_RABIT_Ivan_Final_Sinkron.docx`; Word kedua adalah suplemen.

Korelasi Δp–Δ|g−p| dapat memiliki keterkaitan matematis karena p merupakan komponen error. Normalisasi dan bin tidak mengisolasi sebab-akibat. Data HR independen belum masuk hasil; kandidat yang ditelaah dicatat dalam `protocol/independent_hr_candidate.json`. Replikasi tugas retrospektif harus dibedakan dari validasi outcome resign prospektif.
