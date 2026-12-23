"""Unduh bobot VoxCPM2 (±4,96 GB) ke <folder app>/model — tahan putus.

Uji 23 Des 2026 di PC owner (Indonesia): Hugging Face (Xet) macet di 0 byte; ModelScope ±1 MB/dtk tapi putus beberapa kali
("ConnectionError after 5 retries") → diulang otomatis; berkas .incomplete DISAMBUNG, bukan diulang dari nol.
"""
import sys
import time
from pathlib import Path

APP = Path(__file__).resolve().parent
MODEL = APP / "model"


def lengkap():
    return any((c.parent / "model.safetensors").exists() and (c.parent / "audiovae.pth").exists() for c in MODEL.rglob("config.json"))


def main():
    if lengkap():
        print("Model VoxCPM2 sudah lengkap.", flush=True)
        return 0
    from modelscope import snapshot_download
    for ke in range(1, 31):
        try:
            print(f"Mengunduh model VoxCPM2 (±5 GB) dari ModelScope… percobaan {ke}", flush=True)
            snapshot_download("OpenBMB/VoxCPM2", cache_dir=str(MODEL))
        except Exception as e:  # noqa: BLE001
            print(f"Putus: {str(e)[:160]} — disambung lagi dalam 10 dtk", flush=True)
            time.sleep(10)
        if lengkap():
            print("Model VoxCPM2 lengkap.", flush=True)
            return 0
    print("Unduhan model belum lengkap sesudah 30 percobaan — jalankan Perbarui lagi saat jaringan stabil.", flush=True)
    return 1


if __name__ == "__main__":
    sys.exit(main())
