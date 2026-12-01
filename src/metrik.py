import logging
import math
from collections import deque

import numpy as np
from prometheus_client import Counter, Gauge, Histogram

FITUR_DIPANTAU = [
    "lag_1",
    "lag_3",
    "lag_7",
    "rata_7",
    "simpangan_7",
    "harga_nasional",
    "selisih_nasional",
]

JUMLAH_BIN = 10
UKURAN_JENDELA = 300
MINIMAL_SAMPEL = 30
EPSILON = 1e-6

PSI_PERHATIAN = 0.10
PSI_KRITIS = 0.20

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)

PERMINTAAN = Counter(
    "pangan_permintaan_total",
    "Jumlah permintaan HTTP yang ditangani layanan inferensi.",
    ["endpoint", "status"],
)

DURASI = Histogram(
    "pangan_durasi_permintaan_detik",
    "Lama penanganan satu permintaan, dari masuk sampai jawaban dikirim.",
    ["endpoint"],
    buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0),
)

PREDIKSI_HARGA = Histogram(
    "pangan_prediksi_harga_rupiah",
    "Sebaran harga hasil prediksi untuk tujuh hari ke depan.",
    ["komoditas"],
    buckets=(
        10000, 15000, 20000, 25000, 30000, 40000,
        50000, 60000, 70000, 80000, 100000,
    ),
)

PREDIKSI_PERUBAHAN = Histogram(
    "pangan_prediksi_perubahan_persen",
    "Sebaran perubahan harga yang diprediksi terhadap harga terakhir.",
    ["komoditas"],
    buckets=(-30, -20, -10, -5, 0, 5, 10, 20, 30, 50),
)

MODEL_VERSI = Gauge(
    "pangan_model_versi",
    "Nomor versi model yang sedang dilayani.",
)

MODEL_SIAP = Gauge(
    "pangan_model_siap",
    "Bernilai 1 bila model sudah dimuat dan siap melayani.",
)

ACUAN_RATA = Gauge(
    "pangan_fitur_acuan_rata",
    "Rata-rata fitur pada data latih, dipakai sebagai pembanding.",
    ["fitur"],
)

ACUAN_SIMPANGAN = Gauge(
    "pangan_fitur_acuan_simpangan",
    "Simpangan baku fitur pada data latih.",
    ["fitur"],
)

JENDELA_RATA = Gauge(
    "pangan_fitur_jendela_rata",
    "Rata-rata fitur pada permintaan terakhir yang masuk.",
    ["fitur"],
)

JENDELA_SIMPANGAN = Gauge(
    "pangan_fitur_jendela_simpangan",
    "Simpangan baku fitur pada permintaan terakhir yang masuk.",
    ["fitur"],
)

PSI_FITUR = Gauge(
    "pangan_psi_fitur",
    "Population Stability Index fitur masukan terhadap data latih.",
    ["fitur"],
)

SAMPEL_DRIFT = Gauge(
    "pangan_sampel_drift_total",
    "Banyak nilai yang sedang ditampung pada jendela pengamatan drift.",
)


class PelacakFitur:

    def __init__(self, nama, nilai_acuan):
        acuan = np.asarray(nilai_acuan, dtype=float)
        acuan = acuan[np.isfinite(acuan)]

        self.nama = nama
        self.rata_acuan = float(np.mean(acuan))
        self.simpangan_acuan = float(np.std(acuan))
        self.jendela = deque(maxlen=UKURAN_JENDELA)

        batas = np.quantile(acuan, np.linspace(0, 1, JUMLAH_BIN + 1))
        self.batas = np.unique(batas)
        self.batas[0] = -np.inf
        self.batas[-1] = np.inf

        self.proporsi_acuan = self._proporsi(acuan)

    def _proporsi(self, nilai):
        jumlah, _ = np.histogram(nilai, bins=self.batas)
        total = jumlah.sum()
        if total == 0:
            return np.full(len(jumlah), EPSILON)
        return np.maximum(jumlah / total, EPSILON)

    def catat(self, nilai):
        if nilai is None or not math.isfinite(float(nilai)):
            return
        self.jendela.append(float(nilai))

    def psi(self):
        if len(self.jendela) < MINIMAL_SAMPEL:
            return None

        proporsi = self._proporsi(np.asarray(self.jendela, dtype=float))
        selisih = proporsi - self.proporsi_acuan
        return float(np.sum(selisih * np.log(proporsi / self.proporsi_acuan)))

    def ringkasan(self):
        if not self.jendela:
            return None, None

        nilai = np.asarray(self.jendela, dtype=float)
        return float(np.mean(nilai)), float(np.std(nilai))


_pelacak = {}


def siapkan_acuan(data_latih):
    _pelacak.clear()

    for fitur in FITUR_DIPANTAU:
        if fitur not in data_latih.columns:
            logging.warning("Fitur %s tidak ada pada data acuan", fitur)
            continue

        pelacak = PelacakFitur(fitur, data_latih[fitur])
        _pelacak[fitur] = pelacak

        ACUAN_RATA.labels(fitur=fitur).set(pelacak.rata_acuan)
        ACUAN_SIMPANGAN.labels(fitur=fitur).set(pelacak.simpangan_acuan)
        PSI_FITUR.labels(fitur=fitur).set(0.0)

    logging.info("Acuan drift disiapkan untuk %d fitur", len(_pelacak))


def catat_fitur(baris):
    if not _pelacak:
        return

    for fitur, pelacak in _pelacak.items():
        if fitur in baris:
            pelacak.catat(baris[fitur])

        rata, simpangan = pelacak.ringkasan()
        if rata is not None:
            JENDELA_RATA.labels(fitur=fitur).set(rata)
            JENDELA_SIMPANGAN.labels(fitur=fitur).set(simpangan)

        nilai_psi = pelacak.psi()
        if nilai_psi is not None:
            PSI_FITUR.labels(fitur=fitur).set(nilai_psi)

    contoh = next(iter(_pelacak.values()))
    SAMPEL_DRIFT.set(len(contoh.jendela))


def catat_prediksi(komoditas, harga, perubahan):
    PREDIKSI_HARGA.labels(komoditas=komoditas).observe(float(harga))
    PREDIKSI_PERUBAHAN.labels(komoditas=komoditas).observe(float(perubahan))