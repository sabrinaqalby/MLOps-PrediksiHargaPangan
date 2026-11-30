import argparse
import json
import logging
from pathlib import Path

from predict import bentuk_fitur_inferensi
from train import FITUR, bentuk_tabel_lebar, muat_data

ALAMAT_BAWAAN = "http://localhost:5001/invocations"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)


def susun_payload(terkini):
    nilai = terkini[FITUR].astype(float)

    return {
        "dataframe_split": {
            "columns": FITUR,
            "data": nilai.values.tolist(),
        }
    }


def tampilkan_acuan(terkini):
    print("Baris yang dikirim, berurutan:")
    for _, baris in terkini.iterrows():
        print(
            "  {:<22} tanggal {}  harga terakhir {}".format(
                baris["komoditas"],
                baris["tanggal"].date(),
                int(baris["harga_malang"]),
            )
        )
    print()


def baca_argumen():
    parser = argparse.ArgumentParser(
        description="Menyusun contoh masukan untuk endpoint MLflow."
    )
    parser.add_argument(
        "--komoditas",
        help="Hanya sertakan satu komoditas tertentu.",
    )
    parser.add_argument(
        "--simpan",
        help="Simpan hasilnya ke berkas, misalnya payload.json.",
    )
    parser.add_argument(
        "--perintah",
        action="store_true",
        help="Tampilkan juga perintah curl yang siap dijalankan.",
    )
    parser.add_argument(
        "--alamat",
        default=ALAMAT_BAWAAN,
        help="Alamat endpoint untuk perintah curl.",
    )
    return parser.parse_args()


def main():
    argumen = baca_argumen()

    df = muat_data()
    if df.empty:
        return

    terkini = bentuk_fitur_inferensi(bentuk_tabel_lebar(df))
    if argumen.komoditas:
        terkini = terkini[terkini["komoditas"] == argumen.komoditas]

    if terkini.empty:
        logging.error("Komoditas tidak ditemukan pada data")
        return

    tampilkan_acuan(terkini)
    payload = susun_payload(terkini)
    teks = json.dumps(payload)

    if argumen.simpan:
        Path(argumen.simpan).write_text(teks, encoding="utf-8")
        logging.info("Disimpan ke %s", argumen.simpan)

    print(json.dumps(payload, indent=2))

    if argumen.perintah:
        print("\nPerintah pengujian:\n")
        if argumen.simpan:
            print(
                "curl -s -X POST {} \\\n"
                "  -H 'Content-Type: application/json' \\\n"
                "  -d @{}".format(argumen.alamat, argumen.simpan)
            )
        else:
            print(
                "curl -s -X POST {} \\\n"
                "  -H 'Content-Type: application/json' \\\n"
                "  -d '{}'".format(argumen.alamat, teks)
            )
        print()


if __name__ == "__main__":
    main()