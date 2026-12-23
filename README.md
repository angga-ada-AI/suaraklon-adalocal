# Suara Klon Lokal — adaLOCAL

Klon suaramu **sekali**, lalu buat narasi sepanjang apa pun **di komputermu sendiri** — tanpa kredit per huruf, tanpa
mengirim suara ke mana pun. Mesinnya [VoxCPM2](https://github.com/OpenBMB/VoxCPM) (OpenBMB, Apache-2.0, 30 bahasa termasuk
bahasa Indonesia), dipasang otomatis oleh adaCODE App dari katalog adaLOCAL.

## Yang bisa dilakukan
- **Simpan contoh suara** 5–30 detik (satu orang, bersih). Isi juga teks yang diucapkan untuk mode **ultimate** (lebih mirip).
- **Buat narasi** dari teks apa pun (≤ 6000 huruf) → MP3 48 kHz di `~/adaLOCAL/suara-klon/hasil/`.
- **Perintah dari chat adaGENTIC** (web/HP): "simpan rekaman suara-saya.wav sebagai suara saya", "bacakan naskah ini pakai suara saya".
- **Dipakai otomatis** untuk narasi video (produksi adaPOST) — tanpa biaya suara.

## Kebutuhan & angka uji (23 Des 2026, RTX 2060 SUPER 8 GB)
| | |
|---|---|
| GPU | NVIDIA ≥ 8 GB VRAM (puncak 5,6 GB — mode biasa & ultimate sama) |
| Disk | ±9,5 GB (PyTorch CUDA ±3 GB + model ±5 GB) |
| Kecepatan | 8,4 dtk suara ≈ 29 dtk; memuat model ±60 dtk sekali (tombol **JALANKAN** menahan model di GPU) |

## Alat MCP
`suara_klon_buat` (latar) · `suara_klon_status` · `suara_acuan_simpan` · `suara_acuan_daftar` · `suara_klon_cek`

## CLI
```
env\Scripts\python.exe adalocal_mcp.py --buat naskah.txt narasi.mp3 --suara suaraku [--ultimate]
```

## Etika
Klon suara orang lain **hanya dengan izin orangnya**. Jangan memakai suara klon untuk menipu atau menyamar.

## Isi repo
| Berkas | Isi |
|---|---|
| `adacode.json` | manifes katalog (venv, PyTorch cu128, voxcpm 2.0.3, unduh model ModelScope tahan putus, MCP) |
| `adalocal_mcp.py` | pembungkus: MCP stdio, server latar 127.0.0.1:7862, CLI |
| `unduh_model.py` | pengunduh model yang menyambung otomatis |
| `suara-klon.png`, `gambar.jpg` | ikon & gambar kartu |
