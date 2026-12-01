import argparse
import logging
import random
import subprocess
import threading
import time

import requests

from train import FITUR, bentuk_fitur, bentuk_tabel_lebar, muat_data

ALAMAT_API = "http://localhost:8000"
JUMLAH_REPLIKA = 3
BATAS_WAKTU = 10

# Fitur yang ikut digeser saat menirukan perubahan harga. Fitur lain
# seperti hari_dalam_minggu tidak masuk akal untuk digeser.
FITUR_HARGA = ["lag_1", "lag_3", "lag_7", "rata_7", "harga_nasional"]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)

_kunci = threading.Lock()
_catatan = {"berhasil": 0, "gagal": 0, "total_detik": 0.0}


def cari_porta_replika():
    alamat = []

    for nomor in range(1, JUMLAH_REPLIKA + 1):
        try:
            hasil = subprocess.run(
                ["docker", "compose", "port", "--index", str(nomor),
                 "model-api", "8080"],
                capture_output=True, text=True, timeout=15, check=True,
            )
        except (subprocess.SubprocessError, FileNotFoundError):
            break

        baris = hasil.stdout.strip()
        if ":" in baris:
            alamat.append("http://localhost:" + baris.rsplit(":", 1)[1])

    return alamat


def siapkan_masukan(geser):
    tabel = bentuk_fitur(bentuk_tabel_lebar(muat_data()))
    pengali = 1 + geser / 100

    kumpulan = []
    for _, baris in tabel.iterrows():
        isi = {fitur: float(baris[fitur]) for fitur in FITUR}
        if geser:
            for fitur in FITUR_HARGA:
                isi[fitur] *= pengali
        kumpulan.append(isi)

    return kumpulan


def catat(berhasil, durasi):
    with _kunci:
        _catatan["berhasil" if berhasil else "gagal"] += 1
        _catatan["total_detik"] += durasi


def kirim_prediksi(sesi, masukan):
    baris = random.choice(masukan)
    mulai = time.perf_counter()

    try:
        jawaban = sesi.post(
            ALAMAT_API + "/prediksi",
            json={"data": [baris]},
            timeout=BATAS_WAKTU,
        )
        catat(jawaban.status_code == 200, time.perf_counter() - mulai)
    except requests.RequestException:
        catat(False, time.perf_counter() - mulai)


def kirim_ringkasan(sesi):
    mulai = time.perf_counter()
    try:
        jawaban = sesi.get(ALAMAT_API + "/prediksi", timeout=BATAS_WAKTU)
        catat(jawaban.status_code == 200, time.perf_counter() - mulai)
    except requests.RequestException:
        catat(False, time.perf_counter() - mulai)


def kirim_replika(sesi, alamat, masukan):
    if not alamat:
        return

    baris = random.choice(masukan)
    isi = {
        "dataframe_split": {
            "columns": FITUR,
            "data": [[baris[f] for f in FITUR]],
        }
    }

    try:
        sesi.post(
            random.choice(alamat) + "/invocations",
            json=isi,
            timeout=BATAS_WAKTU,
        )
    except requests.RequestException:
        pass


def pekerja(selesai_pada, jeda, masukan, alamat_replika):
    sesi = requests.Session()
    putaran = 0

    while time.time() < selesai_pada:
        putaran += 1

        # Satu dari sepuluh permintaan memakai endpoint ringkasan agar
        # sebaran harga prediksi ikut terisi, sisanya kirim fitur
        # langsung supaya nilai masukannya beragam.
        if putaran % 10 == 0:
            kirim_ringkasan(sesi)
        else:
            kirim_prediksi(sesi, masukan)

        if putaran % 3 == 0:
            kirim_replika(sesi, alamat_replika, masukan)

        time.sleep(jeda)


def baca_argumen():
    parser = argparse.ArgumentParser(
        description="Membangkitkan beban permintaan ke layanan inferensi."
    )
    parser.add_argument("--durasi", type=int, default=120,
                        help="Lama pengiriman dalam detik.")
    parser.add_argument("--laju", type=float, default=5,
                        help="Target permintaan per detik.")
    parser.add_argument("--pekerja", type=int, default=4,
                        help="Banyak pengirim yang berjalan bersamaan.")
    parser.add_argument("--geser", type=float, default=0,
                        help="Persentase kenaikan harga yang ditirukan.")
    parser.add_argument("--tanpa-replika", action="store_true",
                        help="Jangan kirim permintaan ke replika model.")
    return parser.parse_args()


def main():
    argumen = baca_argumen()

    masukan = siapkan_masukan(argumen.geser)
    if not masukan:
        logging.error("Data masukan kosong")
        return

    alamat_replika = [] if argumen.tanpa_replika else cari_porta_replika()

    logging.info(
        "Mengirim selama %d detik, target %.1f permintaan/detik, "
        "pergeseran harga %.0f%%",
        argumen.durasi, argumen.laju, argumen.geser,
    )
    if alamat_replika:
        logging.info("Replika model yang ikut dibebani: %d", len(alamat_replika))

    jeda = max(argumen.pekerja / argumen.laju, 0.0)
    selesai_pada = time.time() + argumen.durasi
    mulai = time.time()

    utas = [
        threading.Thread(
            target=pekerja,
            args=(selesai_pada, jeda, masukan, alamat_replika),
            daemon=True,
        )
        for _ in range(argumen.pekerja)
    ]

    for satu in utas:
        satu.start()
    for satu in utas:
        satu.join()

    lama = time.time() - mulai
    total = _catatan["berhasil"] + _catatan["gagal"]
    rata = _catatan["total_detik"] / total if total else 0

    print("\nRingkasan pembangkitan beban")
    print("  Lama berjalan     : {:.1f} detik".format(lama))
    print("  Permintaan sukses : {}".format(_catatan["berhasil"]))
    print("  Permintaan gagal  : {}".format(_catatan["gagal"]))
    print("  Throughput        : {:.1f} permintaan/detik".format(total / lama))
    print("  Latensi rata-rata : {:.3f} detik".format(rata))
    print()


if __name__ == "__main__":
    main()