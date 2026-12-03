# Arsip run lengkap

Repo source memuat kode, data, dan ringkasan yang dapat dibaca langsung. Mode baca
hasil mentah Notebook 5–6 dan skrip audit yang membaca model/keluaran per fitting
memerlukan arsip lengkap terpisah berikut.

| Arsip sumber | Ukuran (byte) | SHA-256 |
| --- | ---: | --- |
| `Paket_Replikasi_Attrition_5Seed_RABIT_8859.zip` | 280116256 | `27f7151166e20f2861ed17d9c74c6f9e544ca36fb7474775aea1f5c19f73d2cd` |
| `Lampiran_Revisi_RABIT_8859.zip` | 2056984 | `c8565d6b4585932c5600793056b4e430613278f96053b3e0d047d2685138a26c` |

Arsip pertama memuat model tersimpan dan keluaran rinci lima seed. Arsip kedua
adalah lampiran revisi asal; kode dan berkas CSV/JSON-nya sudah disertakan pada
folder `revision/` repo ini. SHA-256 di atas dihitung dari file aktual yang dipakai,
bukan disalin dari README versi arsip sebelumnya.

## Akses

Tautan unduhan arsip run lengkap **belum ditetapkan oleh penulis** pada paket ini.
Pemilik arsip dapat melampirkannya pada GitHub Release, OneDrive, atau repositori
arsip yang bisa diakses penguji. Perbarui bagian ini dengan URL nyata setelah
unggahan berhasil. Jangan menyatakan arsip tersedia secara publik sebelum itu.

## Pemakaian

1. Unduh atau salin ZIP lengkap dari penulis.
2. Simpan di folder utama repo, sejajar dengan Notebook 5 dan Notebook 6.
3. Cocokkan hash, kemudian jalankan mode baca notebook atau skrip audit.

Windows PowerShell:

```powershell
Get-FileHash Paket_Replikasi_Attrition_5Seed_RABIT_8859.zip -Algorithm SHA256
```

Linux:

```bash
sha256sum Paket_Replikasi_Attrition_5Seed_RABIT_8859.zip
```

Nama dan hash `Paket_Replikasi_Attrition_5Seed_Sinkron_RABIT.zip` pada dokumentasi
asal merujuk varian arsip yang berbeda. Jangan mengganti hash itu dengan asumsi
bahwa dua nama ZIP memiliki byte identik.
