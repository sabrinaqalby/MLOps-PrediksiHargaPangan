# MLOps-PrediksiHargaPangan

Sistem prediksi dan peringatan dini disparitas harga pangan antar daerah di Indonesia.

Repositori ini merupakan proyek mata kuliah Machine Learning Operations (MLOps), Fakultas Ilmu Komputer, Universitas Brawijaya. Proyek dikembangkan secara bertahap melalui rangkaian Lembar Kerja.

## Latar Belakang

Harga bahan pangan pokok berubah setiap hari dan berbeda-beda antar daerah. Sistem pemantauan yang ada saat ini bersifat pelaporan, bukan peramalan yang memberi tahu harga hari ini, tetapi tidak memperkirakan harga minggu depan. Akibatnya intervensi pemerintah cenderung reaktif, dilakukan setelah harga terlanjur melonjak.

Proyek ini membangun sistem machine learning end-to-end yang memprediksi harga komoditas pangan per wilayah dan memberi peringatan dini ketika lonjakan harga diperkirakan terjadi.

## Sumber Data

| Sumber | Peran | Keterangan |
|---|---|---|
| SP2KP Kemendag | Sumber utama | Harga bahan pokok harian per provinsi |
| PIHPS Bank Indonesia | Sumber historis | Arsip harga untuk data latih awal |
| Open-Meteo | Sumber pendukung | Data cuaca sebagai variabel penjelas |

Data bersifat dinamis dan diperbarui setiap hari, sehingga menuntut mekanisme pengambilan berkala dan pelatihan ulang model secara berkelanjutan.

## Struktur Direktori

```
.
├── .devcontainer/    Konfigurasi lingkungan pengembangan Codespaces
├── config/           Berkas konfigurasi proyek
├── data/
│   ├── raw/          Data mentah hasil pengambilan (tidak di-commit)
│   └── processed/    Data hasil pengolahan (tidak di-commit)
├── docs/             Dokumentasi proyek
├── models/           Artefak model terlatih (tidak di-commit)
├── notebooks/        Notebook eksplorasi dan analisis
├── src/              Kode sumber
└── tests/            Pengujian
```

Isi folder `data/` dan `models/` sengaja diabaikan oleh Git melalui `.gitignore`. Git dirancang untuk mengelola kode, bukan berkas data berukuran besar. Pengelolaan versi data akan ditangani menggunakan DVC. Berkas `.gitkeep` dipertahankan agar struktur folder tetap terbaca meskipun isinya kosong.

## Menjalankan Proyek

### Melalui GitHub Codespaces

1. Klik tombol **Code** pada halaman repositori
2. Pilih tab **Codespaces**, lalu **Create codespace on main**
3. Tunggu proses pembangunan selesai dan dependencies terpasang otomatis melalui `devcontainer.json`

### Melalui lingkungan lokal

```bash
git clone https://github.com/sabrinaqalby/MLOps-PrediksiHargaPangan.git
cd MLOps-PrediksiHargaPangan
pip install -r requirements.txt
```

### Verifikasi lingkungan

```bash
python src/hello.py
```

Keluaran yang diharapkan: `Hello MLOps`

## Pengambilan dan Prapemrosesan Data

### Menjalankan pengambilan data

```bash
# Ambil data hari ini
python src/ingest_data.py

# Ambil data tanggal tertentu
python src/ingest_data.py --tanggal 2026-09-27 --pembanding 2026-09-26
```

Hasilnya disimpan di `data/raw/` dengan nama
`sp2kp_<tanggal-data>_<waktu-pengambilan>.csv`. Karena nama file
memuat waktu pengambilan, menjalankan script berulang kali tidak
menimpa data sebelumnya. Setiap file CSV disertai file `.json` berisi
metadata: `source_url`, `accessed_at`, `tanggal_data`, dan
`record_count`.

Script mencoba ulang hingga 3 kali bila koneksi gagal, dengan jeda 5
detik antar percobaan.

Kolom pada data mentah: `tanggal`, `wilayah`, `komoditas`, `satuan`,
`harga`, `sumber`, `source_url`, `accessed_at`, `http_status`.

### Menjalankan prapemrosesan

```bash
python src/preprocess.py
```

Script membaca seluruh file di `data/raw/`, lalu:

1. Menyeragamkan tipe data dan penulisan teks
2. Mengubah harga bernilai 0 menjadi kosong. API mengembalikan 0 pada
   akhir pekan dan hari libur karena tidak ada survei pasar
3. Membuang baris yang kehilangan kolom kunci
4. Membuang duplikat, menyisakan baris dengan waktu pengambilan
   terbaru
5. Mengisi harga kosong dengan interpolasi, maksimal 3 hari berturut-
   turut, ditandai pada kolom `hasil_interpolasi`
6. Menandai perubahan harga di atas 50% pada kolom `lonjakan_ekstrem`

Hasilnya disimpan ke `data/processed/harga_bersih.csv` dengan kolom:
`tanggal`, `wilayah`, `komoditas`, `satuan`, `harga`,
`hasil_interpolasi`, `perubahan_persen`, `lonjakan_ekstrem`, `sumber`.

### Catatan

Sampel data mentah disertakan di data/raw/ agar hasil ingestion dapat diperiksa langsung dari repositori.

## Lisensi

MIT License: lihat berkas [LICENSE](LICENSE).

## Versioning Data dengan DVC

Dataset tidak disimpan langsung di Git, melainkan dilacak DVC. Git
hanya menyimpan file penunjuk `data/raw.dvc` berisi hash, sedangkan
isi datanya disimpan di remote storage.

### Kenapa versioning data penting

Model yang sama bisa menghasilkan prediksi berbeda kalau dilatih
dengan data yang berbeda. Tanpa catatan versi data, hasil pelatihan
tidak bisa diulang dan kesalahan prediksi sulit ditelusuri sumbernya.

Data proyek ini bertambah setiap hari, jadi isi `data/raw/` hari ini
tidak sama dengan minggu lalu. Dengan DVC, setiap commit Git terhubung
ke versi data tertentu lewat hash di `data/raw.dvc`. Artinya setiap
model bisa ditelusuri dilatih memakai data yang mana, dan versi lama
bisa dipulihkan kapan saja.

### Alur menambah versi data

```bash
python src/ingest_data.py      # ambil data baru
dvc status                     # cek perubahan
dvc add data/raw               # catat versi baru
git add data/raw.dvc
git commit -m "feat: data versi <tanggal>"
dvc push                       # kirim ke remote
```

### Memulihkan versi lama

```bash
git checkout <commit-hash>
dvc pull
```

### Melihat perbedaan antar versi

```bash
dvc diff HEAD~1 HEAD
```

## Model yang Aktif Digunakan

| | Keterangan |
|---|---|
| Nama di registry | `model-harga-pangan-malang` |
| Versi aktif | Version 2 |
| Alias | `production` |
| Run asal | `rf_v3_20261102` |
| Versi data (DVC) | `16642fe369c112dcf45f005a4b97b7b7` |

Version 2 dipilih karena RMSE-nya paling rendah, 5543,4 berbanding 5679,8
pada Version 1, dan R²-nya paling tinggi, 0,907 berbanding 0,902. RMSE
dipakai sebagai patokan utama karena sistem ini ditujukan sebagai peringatan
dini lonjakan harga, sehingga kesalahan prediksi yang besar lebih merugikan
daripada banyaknya kesalahan kecil.

Version 2 memang sedikit kalah pada MAE dan MAPE. Itu konsekuensi dari pohon
yang dibatasi lebih dangkal: prediksinya lebih konservatif, sehingga meleset
tipis lebih sering tapi jarang meleset jauh.

Layanan inferensi memanggil model lewat alias, bukan nomor versi:

    mlflow.pyfunc.load_model("models:/model-harga-pangan-malang@production")

Dengan begitu pergantian versi model cukup dilakukan dengan memindahkan alias
`production` ke versi baru, tanpa mengubah kode.

Metadata versi aktif tersimpan di `models/model_produksi.yaml`, dan artefak
modelnya dilacak DVC lewat `models/model_produksi.dvc`.

## Menjalankan Seluruh Sistem dengan Docker Compose

Sistem terdiri dari tiga layanan yang dijalankan bersama dalam satu jaringan
bridge bernama `pangan-ml-net`.

| Layanan | Port | Keterangan |
|---|---|---|
| `postgres` | — | Database metadata MLflow, tidak dibuka ke luar |
| `mlflow-server` | 5000 | Tracking server dan Model Registry |
| `api-service` | 8000 | Layanan inferensi harga pangan |

### Menjalankan

    docker compose up -d --build
    docker compose ps

Urutan hidupnya diatur oleh `depends_on`: `api-service` baru dijalankan setelah
`mlflow-server` dinyatakan sehat, dan `mlflow-server` menunggu `postgres` siap
menerima koneksi.

### Mengisi registry pada penggunaan pertama

Registry masih kosong saat sistem baru pertama kali dijalankan. Latih satu model
lalu tandai sebagai Production:

    export MLFLOW_TRACKING_URI=http://localhost:5000
    python src/train.py --n-estimators 500 --max-depth 4 \
      --min-samples-leaf 5 --nama-run docker_v1 --daftarkan
    python src/kelola_registry.py --versi 1 --tahap Production

### Memakai layanan

    curl http://localhost:8000/model
    curl http://localhost:8000/prediksi
    curl "http://localhost:8000/prediksi?komoditas=Cabai%20Rawit%20Merah"

Dashboard MLflow dapat dibuka di `http://localhost:5000`, dan dokumentasi API
otomatis di `http://localhost:8000/docs`.

### Menghentikan

    docker compose down

Perintah itu menghapus kontainer, tetapi isi volume `pangan-pg-data` dan
`pangan-mlflow-artifacts` tetap tersimpan, sehingga model yang sudah terdaftar
masih ada ketika sistem dijalankan kembali. Tambahkan `-v` bila datanya memang
ingin dihapus sekalian.

### Catatan

Model tidak ikut disalin ke dalam image `api-service`. Layanan menariknya dari
Model Registry lewat alamat `http://mlflow-server:5000`, yaitu nama layanan di
dalam jaringan Docker, bukan alamat IP. Pergantian versi model cukup dilakukan
dengan memindahkan alias `production` di registry, tanpa membangun ulang image.

## Layanan Inferensi Bawaan MLflow

Selain `api-service` yang ditulis sendiri, sistem menjalankan `model-api`:
layanan inferensi yang image-nya dihasilkan langsung oleh MLflow dari model
yang terdaftar di registry, tanpa kode buatan tangan.

### Membangun ulang image model

Dijalankan ketika versi model di registry berganti:

    export MLFLOW_TRACKING_URI=http://localhost:5000
    mlflow models build-docker \
      --model-uri "models:/model-harga-pangan-malang@production" \
      --name pangan-model-api:1.0

### Mengakses endpoint

Layanan ini menyediakan `POST /invocations` untuk prediksi dan `GET /ping`
untuk pemeriksaan kesehatan.

Porta host tiap replika diberikan otomatis oleh Docker, jadi nomornya dilihat
dulu:

    docker compose port --index 1 model-api 8080

Menyusun contoh masukan dari data terbaru, lalu mengirimkannya:

    python src/contoh_payload.py --komoditas "Cabai Rawit Merah" \
      --simpan payload.json
    curl -s -X POST http://localhost:<porta>/invocations \
      -H 'Content-Type: application/json' -d @payload.json

Dari dalam jaringan Docker, alamatnya cukup `http://model-api:8080`. Nama itu
diterjemahkan bergantian ke seluruh replika yang hidup, sehingga permintaan
terbagi di antara mereka tanpa perlu load balancer terpisah.

### Mengubah jumlah replika

Secara bawaan tiga replika, diatur lewat `deploy.replicas` pada
`docker-compose.yaml`. Jumlahnya dapat diubah sewaktu-waktu tanpa menyunting
berkas apa pun:

    docker compose up -d --scale model-api=5    # naikkan ke lima
    docker compose up -d --scale model-api=3    # kembalikan ke tiga

Layanan `model-api` sengaja tidak diberi `container_name` dan tidak memakai
porta host tetap, karena keduanya membuat replikasi gagal: nama kontainer harus
unik, dan porta host tidak bisa dipakai bersama.

## Pemantauan dan Dashboard

Sistem yang sudah berjalan belum tentu sistem yang sehat. Layanan bisa
tetap menjawab dengan cepat sambil mengeluarkan angka yang sudah
melenceng, dan itu tidak terlihat dari log maupun dari status kontainer.
Karena itu tiga hal dipantau sekaligus: kesehatan layanan, keluaran
model, dan pergeseran data yang masuk.

Pemantauannya dijalankan bersama layanan lain lewat `docker compose`,
dengan tiga komponen tambahan:

| Komponen | Porta | Tugas |
|---|---|---|
| `prometheus` | 9090 | mengambil dan menyimpan metrik, retensi 7 hari |
| `grafana` | 3000 | menampilkan dashboard |
| `eksportir-kontainer` | 9100 | membaca pemakaian CPU dan memori tiap kontainer |

### Menjalankan

```bash
docker compose up -d
```

Setelah seluruh kontainer sehat, dashboard dibuka di
`http://localhost:3000`, menu Dashboards → **Pemantauan Prediksi Harga
Pangan**. Tidak perlu membuat panel sendiri: sumber data dan seluruh
panel disiapkan dari berkas di folder `monitoring/`, sehingga dashboard
yang sama langsung muncul di mesin mana pun.

Prometheus dibuka di `http://localhost:9090`. Halaman Status → Targets
memperlihatkan ketiga sumber metrik beserta keadaannya.

### Metrik yang dikumpulkan

Layanan inferensi diinstrumentasi dengan `prometheus_client`. Definisi
metriknya dipisah ke `src/metrik.py` agar `src/api.py` tetap mudah
dibaca.

| Metrik | Jenis | Keterangan |
|---|---|---|
| `pangan_permintaan_total` | Counter | jumlah permintaan per endpoint dan status |
| `pangan_durasi_permintaan_detik` | Histogram | lama penanganan permintaan |
| `pangan_prediksi_harga_rupiah` | Histogram | sebaran harga hasil prediksi per komoditas |
| `pangan_prediksi_perubahan_persen` | Histogram | sebaran perubahan harga yang diprediksi |
| `pangan_model_versi`, `pangan_model_siap` | Gauge | versi model yang dilayani dan kesiapannya |
| `pangan_psi_fitur` | Gauge | PSI tiap fitur masukan terhadap data latih |
| `pangan_fitur_jendela_rata`, `pangan_fitur_acuan_rata` | Gauge | rata-rata fitur pada permintaan terakhir dan pada data latih |
| `pangan_kontainer_cpu_persen`, `pangan_kontainer_memori_bytes` | Gauge | pemakaian sumber daya tiap kontainer |

Seluruh metrik layanan tersedia di `http://localhost:8000/metrics`.

### Pemantauan pergeseran data

Pergeseran diukur dengan Population Stability Index. Nilai tiap fitur
pada data latih dibagi menjadi sepuluh kelompok berukuran sama, lalu
proporsi isi tiap kelompok dibandingkan dengan proporsi pada tiga ratus
permintaan terakhir. Pembandingnya data latih, bukan rata-rata berjalan,
supaya yang diukur adalah jarak terhadap kondisi saat model dibuat.

Ambang yang dipakai mengikuti kesepakatan yang lazim:

| PSI | Tafsiran |
|---|---|
| di bawah 0,10 | distribusi stabil |
| 0,10 – 0,20 | pergeseran sedang, perlu diamati |
| di atas 0,20 | pergeseran berarti, model perlu ditinjau |

Yang dicatat hanya fitur dari `POST /prediksi`, satu-satunya endpoint
yang fiturnya benar-benar dikirim pemanggil. `GET /prediksi` tidak ikut
dicatat karena selalu memakai baris terbaru tiap komoditas; nilainya
sama setiap kali dipanggil, sehingga kalau ikut masuk jendela
pengamatan, distribusinya menumpuk dan PSI naik tanpa ada pergeseran
yang sungguhan terjadi.

### Membangkitkan beban

Dashboard tidak berguna bila tidak ada lalu lintas yang diamati.
`src/uji_beban.py` mengirim permintaan terus-menerus selama rentang
waktu tertentu, dengan masukan diambil acak dari riwayat data agar
nilainya beragam.

```bash
# Lalu lintas normal
python src/uji_beban.py --durasi 420 --laju 6

# Menirukan lonjakan harga 25 persen
python src/uji_beban.py --durasi 300 --laju 6 --geser 25
```

Opsi `--geser` menaikkan fitur harga sekian persen. Pada pengujian
dengan pergeseran 25 persen, PSI kelima fitur harga naik dari kisaran
0,02 menjadi di atas 1,1, sementara `simpangan_7` dan `selisih_nasional`
tetap di bawah 0,02. Keduanya memang tidak ikut naik karena merupakan
selisih antar-harga, bukan tingkat harga, dan menaikkan semua harga
secara serentak tidak mengubah jaraknya. Dengan begitu PSI tidak hanya
memberi tahu bahwa ada pergeseran, tetapi juga menunjuk fitur mana yang
bergeser.

### Catatan pemakaian sumber daya

Layanan model dijalankan dari image yang dihasilkan MLflow, sehingga
tidak dapat diinstrumentasi dari dalam dan pemakaian sumber dayanya
hanya terbaca dari luar. Peran itu biasanya dipegang cAdvisor, namun
cAdvisor gagal membaca kontainer pada Docker yang menyimpan image lewat
containerd dengan storage driver `overlayfs`, karena masih mencari tata
letak `overlay2` yang lama:

```
failed to identify the read-write layer ID for container <id>
```

Cgroup tiap kontainer terbaca, tetapi kontainernya gagal didaftarkan dan
tidak ada opsi yang dapat melewatinya. Angka pemakaian karena itu
diambil langsung dari Docker Engine API oleh `src/eksportir_kontainer.py`,
sumber yang sama dengan perintah `docker stats`. Nama kontainer ikut
terbaca apa adanya, bukan berupa hash cgroup, dan tidak ada kontainer
yang perlu dijalankan dengan hak istimewa.
