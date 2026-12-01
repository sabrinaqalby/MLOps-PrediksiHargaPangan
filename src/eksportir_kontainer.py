import http.client
import json
import logging
import os
import socket
import time
from concurrent.futures import ThreadPoolExecutor

from prometheus_client import Gauge, start_http_server

SOKET_DOCKER = os.environ.get("SOKET_DOCKER", "/var/run/docker.sock")
PORTA = int(os.environ.get("PORTA_EKSPORTIR", "9100"))
JEDA = int(os.environ.get("JEDA_DETIK", "10"))

# Hanya kontainer milik proyek ini yang dipantau, supaya grafik tidak
# tercampur kontainer lain yang mungkin berjalan di mesin yang sama.
PROYEK = os.environ.get("NAMA_PROYEK", "prediksi-harga-pangan")

BATAS_WAKTU = 20
PEKERJA = 10

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)

CPU = Gauge(
    "pangan_kontainer_cpu_persen",
    "Pemakaian CPU kontainer dalam persen satu inti penuh.",
    ["kontainer"],
)

MEMORI = Gauge(
    "pangan_kontainer_memori_bytes",
    "Pemakaian memori kontainer saat ini.",
    ["kontainer"],
)

MEMORI_BATAS = Gauge(
    "pangan_kontainer_memori_batas_bytes",
    "Batas memori yang diberikan kepada kontainer.",
    ["kontainer"],
)

JUMLAH = Gauge(
    "pangan_kontainer_terpantau",
    "Banyak kontainer proyek yang sedang berjalan dan terbaca.",
)


class KoneksiSoket(http.client.HTTPConnection):

    def __init__(self, jalur):
        super().__init__("localhost", timeout=BATAS_WAKTU)
        self.jalur = jalur

    def connect(self):
        """Sambungkan ke berkas soket alih-alih ke alamat jaringan."""
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(BATAS_WAKTU)
        self.sock.connect(self.jalur)


def panggil(jalur):
    koneksi = KoneksiSoket(SOKET_DOCKER)
    try:
        koneksi.request("GET", jalur)
        jawaban = koneksi.getresponse()
        isi = jawaban.read()
        if jawaban.status != 200:
            logging.warning("Docker menjawab %d untuk %s", jawaban.status, jalur)
            return None
        return json.loads(isi)
    except (OSError, ValueError) as galat:
        logging.warning("Permintaan %s gagal: %s", jalur, galat)
        return None
    finally:
        koneksi.close()


def daftar_kontainer():
    isi = panggil("/containers/json")
    if not isi:
        return []

    hasil = []
    for satu in isi:
        label = satu.get("Labels") or {}
        if label.get("com.docker.compose.project") != PROYEK:
            continue

        nama = (satu.get("Names") or ["/tanpa-nama"])[0].lstrip("/")
        hasil.append((nama, satu["Id"]))

    return sorted(hasil)


def hitung_cpu(statistik):
    sekarang = statistik.get("cpu_stats") or {}
    sebelum = statistik.get("precpu_stats") or {}

    pemakaian = (sekarang.get("cpu_usage") or {}).get("total_usage", 0)
    pemakaian_lalu = (sebelum.get("cpu_usage") or {}).get("total_usage", 0)

    sistem = sekarang.get("system_cpu_usage", 0)
    sistem_lalu = sebelum.get("system_cpu_usage", 0)

    selisih = pemakaian - pemakaian_lalu
    selisih_sistem = sistem - sistem_lalu

    if selisih <= 0 or selisih_sistem <= 0:
        return 0.0

    inti = sekarang.get("online_cpus")
    if not inti:
        inti = len((sekarang.get("cpu_usage") or {}).get("percpu_usage") or [1])

    return selisih / selisih_sistem * inti * 100


def hitung_memori(statistik):
    memori = statistik.get("memory_stats") or {}
    rincian = memori.get("stats") or {}

    pakai = memori.get("usage", 0)
    cache = rincian.get("inactive_file", rincian.get("total_inactive_file", 0))

    return max(pakai - cache, 0), memori.get("limit", 0)


def ambil_satu(kontainer):
    nama, nomor = kontainer

    statistik = panggil("/containers/" + nomor + "/stats?stream=false")
    if not statistik:
        return None

    pakai, batas = hitung_memori(statistik)
    return nama, hitung_cpu(statistik), pakai, batas


def perbarui():
    kontainer = daftar_kontainer()
    if not kontainer:
        logging.warning("Tidak ada kontainer proyek %s yang terbaca", PROYEK)
        JUMLAH.set(0)
        return

    with ThreadPoolExecutor(max_workers=PEKERJA) as kolam:
        hasil = [satu for satu in kolam.map(ambil_satu, kontainer) if satu]

    # Nilai lama dibuang lebih dulu agar kontainer yang sudah berhenti
    # tidak tertinggal sebagai garis datar pada grafik.
    CPU.clear()
    MEMORI.clear()
    MEMORI_BATAS.clear()

    for nama, cpu, pakai, batas in hasil:
        CPU.labels(kontainer=nama).set(cpu)
        MEMORI.labels(kontainer=nama).set(pakai)
        if batas:
            MEMORI_BATAS.labels(kontainer=nama).set(batas)

    JUMLAH.set(len(hasil))


def main():
    if not os.path.exists(SOKET_DOCKER):
        logging.error("Soket Docker tidak ditemukan di %s", SOKET_DOCKER)
        return

    start_http_server(PORTA)
    logging.info("Eksportir kontainer melayani di porta %d", PORTA)

    while True:
        try:
            perbarui()
        except Exception as galat:  # noqa: BLE001
            logging.warning("Pembaruan metrik gagal: %s", galat)
        time.sleep(JEDA)


if __name__ == "__main__":
    main()