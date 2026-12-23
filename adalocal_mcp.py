"""Suara Klon Lokal (VoxCPM2) — pembungkus adaLOCAL: server MCP stdio, server latar (model tetap termuat), dan CLI.

  python adalocal_mcp.py <folder_kerja>                      server MCP stdio (dipanggil adaCODE App / adaGENTIC)
  python adalocal_mcp.py --server                            server latar 127.0.0.1:7862 (tombol JALANKAN) — model dimuat SEKALI
  python adalocal_mcp.py --buat <teks.txt> <keluar.mp3> [--suara NAMA | --acuan BERKAS] [--ultimate] [--folder DIR]
  python adalocal_mcp.py --check                             cek model & GPU

Klon suara 100% di komputer ini (tanpa kredit, tanpa internet sesudah model terunduh). Hasil & suara acuan di
<folder_kerja>/suara-klon/. Satu panggilan memuat model ±60 dtk bila server latar belum menyala; dengan server latar
langsung bekerja (±5× durasi suara di RTX 2060 SUPER, uji 23 Des 2026).
"""
import json
import re
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

FOLDER_APP = Path(__file__).resolve().parent
PORT = 7862
JEDA_KALIMAT = 0.12          # detik hening antar-kalimat (owner 23 Des: ritme 0,28 dtk terasa terputus)
# Varian D dipilih owner 23 Des ("ini bagus"): arahan gaya di SETIAP kalimat → tempo lebih cepat & nada antusias. "tanpa" = matikan.
GAYA_BAWAAN = "(tempo agak cepat, nada antusias seperti kreator video)"
MAKS_HURUF = 6000
TANPA_JENDELA = 0x08000000 if sys.platform == "win32" else 0
DETACHED = 0x00000008 if sys.platform == "win32" else 0
RE_NAMA = re.compile(r"^[a-z0-9][a-z0-9_-]{0,39}$")
_model = None
_kunci = threading.Lock()


def jalur_model():
    for c in FOLDER_APP.joinpath("model").rglob("config.json"):
        if (c.parent / "model.safetensors").exists():
            return c.parent
    return None


def muat_model():
    global _model
    if _model is None:
        from voxcpm import VoxCPM
        p = jalur_model()
        if not p:
            raise RuntimeError("model VoxCPM2 belum terunduh — jalankan Perbarui di adaLOCAL")
        _model = VoxCPM.from_pretrained(str(p), load_denoiser=False)
    return _model


def kerja_dir(akar):
    d = Path(akar) / "suara-klon"
    for s in ("acuan", "hasil", "pekerjaan"):
        (d / s).mkdir(parents=True, exist_ok=True)
    return d


def pecah_kalimat(teks):
    """Teks panjang → kalimat (VoxCPM paling stabil per kalimat). Kalimat > 220 huruf dipecah lagi di koma."""
    teks = re.sub(r"\s+", " ", teks.strip())
    hasil = []
    for k in re.split(r"(?<=[.!?…])\s+", teks):
        while len(k) > 220 and "," in k[60:220]:
            i = k.rfind(",", 60, 220) + 1
            hasil.append(k[:i].strip()); k = k[i:].strip()
        if k:
            hasil.append(k)
    return hasil


def buat_suara(teks, keluar, acuan=None, transkrip=None, ultimate=False, gaya=""):
    """→ {jalur, durasi_detik, detik_proses, kalimat}. acuan = berkas wav/mp3; ultimate butuh transkrip acuan."""
    import numpy as np
    import soundfile as sf
    if not teks or len(teks) > MAKS_HURUF:
        raise ValueError(f"teks kosong atau lebih dari {MAKS_HURUF} huruf")
    if ultimate and not transkrip:
        raise ValueError("mode ultimate butuh transkrip acuan (teks yang diucapkan di rekaman acuan)")
    # arahan gaya hanya utk mode biasa: di mode ultimate arahan berbahasa Inggris terbukti ikut TERBACA (uji 23 Des, varian C)
    gaya = "" if (ultimate or str(gaya).strip().lower() == "tanpa") else (str(gaya).strip() or GAYA_BAWAAN)
    with _kunci:
        m = muat_model()
        t0 = time.time()
        sr = m.tts_model.sample_rate
        potong = []
        kal = pecah_kalimat(teks)
        for i, k in enumerate(kal):
            arg = {"text": (gaya + k) if gaya else k}
            if acuan:
                arg["reference_wav_path"] = str(acuan)
                if ultimate:
                    arg.update(prompt_wav_path=str(acuan), prompt_text=transkrip)
            potong.append(m.generate(**arg))
            potong.append(np.zeros(int(sr * JEDA_KALIMAT), dtype=np.float32))
        wav = np.concatenate(potong[:-1]) if potong else np.zeros(1, dtype=np.float32)
        keluar = Path(keluar)
        keluar.parent.mkdir(parents=True, exist_ok=True)
        fmt = "MP3" if keluar.suffix.lower() == ".mp3" else "WAV"
        sf.write(str(keluar), wav, sr, format=fmt)
        return {"jalur": str(keluar), "durasi_detik": round(len(wav) / sr, 2), "detik_proses": round(time.time() - t0, 1), "kalimat": len(kal)}


# ── server latar (model tetap termuat) ─────────────────────────────────────────────────────────────────
def server_latar():
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    muat_model()

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _kirim(self, kode, obj):
            b = json.dumps(obj, ensure_ascii=False).encode()
            self.send_response(kode); self.send_header("Content-Type", "application/json"); self.end_headers(); self.wfile.write(b)

        def do_GET(self):
            self._kirim(200, {"siap": True, "model": str(jalur_model())})

        def do_POST(self):
            try:
                a = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                self._kirim(200, buat_suara(a["teks"], a["keluar"], a.get("acuan"), a.get("transkrip"), bool(a.get("ultimate")), a.get("gaya", "")))
            except Exception as e:  # noqa: BLE001
                self._kirim(500, {"galat": str(e)[:300]})

    print(f"Suara Klon Lokal siap di 127.0.0.1:{PORT} (model termuat).", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()


def server_hidup():
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/", timeout=2) as r:
            return json.loads(r.read()).get("siap") is True
    except Exception:  # noqa: BLE001
        return False


def buat_lewat_server(a):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/", data=json.dumps(a).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as r:
        return json.loads(r.read())


def buat(a):
    """Pilih jalan: server latar (cepat) atau muat di proses ini (±60 dtk tambahan)."""
    if server_hidup():
        r = buat_lewat_server(a)
        if "galat" in r:
            raise RuntimeError(r["galat"])
        return r
    return buat_suara(a["teks"], a["keluar"], a.get("acuan"), a.get("transkrip"), bool(a.get("ultimate")), a.get("gaya", ""))


# ── acuan suara ────────────────────────────────────────────────────────────────────────────────────────
def jalur_aman(akar, rel):
    p = (Path(akar) / str(rel)).resolve()
    if Path(akar).resolve() not in p.parents and p != Path(akar).resolve():
        raise PermissionError("berkas harus di dalam folder kerja adaLOCAL")
    if not p.exists():
        raise FileNotFoundError(f"berkas tidak ada: {rel}")
    return p


def acuan_dari_nama(d, nama):
    meta = d / "acuan" / f"{nama}.json"
    if not RE_NAMA.match(nama or "") or not meta.exists():
        raise FileNotFoundError(f"suara acuan '{nama}' belum disimpan — pakai suara_acuan_simpan dulu (lihat suara_acuan_daftar)")
    m = json.loads(meta.read_text(encoding="utf-8"))
    return d / "acuan" / m["berkas"], m.get("transkrip")


def simpan_acuan(akar, nama, berkas, transkrip=None):
    import soundfile as sf
    if not RE_NAMA.match(nama or ""):
        raise ValueError("nama acuan: huruf kecil/angka/-/_ (maks 40)")
    d = kerja_dir(akar)
    sumber = jalur_aman(akar, berkas)
    data, sr = sf.read(str(sumber), always_2d=False)
    if getattr(data, "ndim", 1) > 1:
        data = data.mean(axis=1)
    dur = len(data) / sr
    if dur < 3 or dur > 60:
        raise ValueError(f"rekaman acuan {dur:.1f} dtk — pakai 5–30 dtk suara bersih satu orang")
    sf.write(str(d / "acuan" / f"{nama}.wav"), data, sr, format="WAV")
    meta = {"nama": nama, "berkas": f"{nama}.wav", "durasi_detik": round(dur, 1), "transkrip": (transkrip or "").strip() or None,
            "disimpan": time.strftime("%Y-%m-%d %H:%M")}
    (d / "acuan" / f"{nama}.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    return meta


# ── MCP ────────────────────────────────────────────────────────────────────────────────────────────────
ALAT = [
    {"name": "suara_klon_buat", "description": (
        "Buat suara narasi dgn SUARA KLON di komputer ini (tanpa kredit). Teks panjang dipecah per kalimat. Berjalan di LATAR: "
        "hasilnya dipantau dgn suara_klon_status. Mode ultimate (lebih mirip) memakai transkrip acuan yang disimpan."),
     "inputSchema": {"type": "object", "properties": {
         "teks": {"type": "string", "description": "teks yang diucapkan (≤ 6000 huruf)"},
         "suara": {"type": "string", "description": "nama suara acuan tersimpan (suara_acuan_daftar)"},
         "mode": {"type": "string", "enum": ["biasa", "ultimate"], "description": "ultimate = lebih mirip, butuh transkrip acuan"},
         "gaya": {"type": "string", "description": "opsional (mode biasa): arahan gaya tiap kalimat, mis. '(tenang, pelan)'. Bawaan: tempo agak cepat, nada antusias. 'tanpa' = tanpa arahan"},
         "nama_berkas": {"type": "string", "description": "opsional, nama berkas hasil (tanpa ekstensi)"}},
         "required": ["teks", "suara"]}},
    {"name": "suara_klon_status", "description": "Status pekerjaan suara_klon_buat terakhir (atau `pekerjaan`): berjalan/selesai/gagal + jalur hasil.",
     "inputSchema": {"type": "object", "properties": {"pekerjaan": {"type": "string"}}}},
    {"name": "suara_acuan_simpan", "description": (
        "Simpan rekaman suara (5–30 dtk, satu orang, bersih) di folder kerja adaLOCAL sbg suara acuan bernama. Isi `transkrip` "
        "(teks persis yang diucapkan) agar mode ultimate bisa dipakai."),
     "inputSchema": {"type": "object", "properties": {"nama": {"type": "string"}, "berkas": {"type": "string", "description": "jalur relatif folder kerja"},
                                                       "transkrip": {"type": "string"}}, "required": ["nama", "berkas"]}},
    {"name": "suara_acuan_daftar", "description": "Daftar suara acuan tersimpan.", "inputSchema": {"type": "object", "properties": {}}},
    {"name": "suara_klon_cek", "description": "Cek kesiapan: model terunduh, server latar menyala, GPU.", "inputSchema": {"type": "object", "properties": {}}},
]
KELAS = {"suara_klon_buat": "tulis", "suara_klon_status": "baca", "suara_acuan_simpan": "tulis", "suara_acuan_daftar": "baca", "suara_klon_cek": "baca"}


def hasil(obj, galat=False):
    return {"content": [{"type": "text", "text": json.dumps(obj, ensure_ascii=False)}], "isError": galat}


def gpu():
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.used", "--format=csv,noheader"], capture_output=True,
                           text=True, timeout=10, creationflags=TANPA_JENDELA)
        return r.stdout.strip() or None
    except Exception:  # noqa: BLE001
        return None


def panggil_alat(nama, a, akar):
    d = kerja_dir(akar)
    if nama == "suara_klon_cek":
        return hasil({"model": str(jalur_model()) if jalur_model() else None, "server_latar": server_hidup(), "gpu": gpu(),
                      "catatan": "Nyalakan server latar (tombol JALANKAN di adaLOCAL) supaya tiap suara tak memuat model ±60 dtk."})
    if nama == "suara_acuan_daftar":
        daftar = [json.loads(f.read_text(encoding="utf-8")) for f in sorted((d / "acuan").glob("*.json"))]
        return hasil({"suara": [{k: m[k] for k in ("nama", "durasi_detik", "disimpan")} | {"ultimate": bool(m.get("transkrip"))} for m in daftar]})
    if nama == "suara_acuan_simpan":
        return hasil({"berhasil": True, **simpan_acuan(akar, a.get("nama"), a.get("berkas"), a.get("transkrip"))})
    if nama == "suara_klon_buat":
        acuan, transkrip = acuan_dari_nama(d, a.get("suara"))
        ultimate = a.get("mode") == "ultimate"
        if ultimate and not transkrip:
            return hasil({"berhasil": False, "kesimpulan": "suara ini disimpan tanpa transkrip — simpan ulang dgn transkrip atau pakai mode biasa"}, True)
        jid = time.strftime("%Y%m%d-%H%M%S")
        nb = re.sub(r"[^a-z0-9_-]", "", str(a.get("nama_berkas") or "").lower())[:40] or f"suara-{jid}"
        job = {"id": jid, "status": "berjalan", "teks": str(a.get("teks", "")), "keluar": str(d / "hasil" / f"{nb}.mp3"), "acuan": str(acuan),
               "transkrip": transkrip, "ultimate": ultimate, "gaya": str(a.get("gaya") or ""), "mulai": time.time()}
        bj = d / "pekerjaan" / f"{jid}.json"
        bj.write_text(json.dumps(job, ensure_ascii=False), encoding="utf-8")
        subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--pekerja", str(bj)], cwd=str(FOLDER_APP),
                         creationflags=TANPA_JENDELA | DETACHED, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, close_fds=True)
        return hasil({"status": "berjalan", "pekerjaan": jid, "perkiraan": f"±{max(1, len(job['teks']) // 60)} mnt" + ("" if server_hidup() else " (+1 mnt memuat model)"),
                      "pantau": {"alat": "lokal_mcp_panggil", "argumen": {"id": "suara-klon", "alat": "suara_klon_status"}}})
    if nama == "suara_klon_status":
        semua = sorted((d / "pekerjaan").glob("*.json"), key=lambda p: p.stat().st_mtime)
        f = (d / "pekerjaan" / f"{a['pekerjaan']}.json") if a.get("pekerjaan") else (semua[-1] if semua else None)
        if not f or not f.exists():
            return hasil({"berhasil": False, "kesimpulan": "belum ada pekerjaan"}, True)
        j = json.loads(f.read_text(encoding="utf-8"))
        r = {k: j.get(k) for k in ("id", "status", "galat", "hasil")}
        if j.get("status") == "selesai":
            r["jalur_relatif"] = str(Path(j["hasil"]["jalur"]).relative_to(Path(akar))).replace("\\", "/")
            r["berhasil"] = True
        return hasil(r, j.get("status") == "gagal")
    raise KeyError(nama)


def pekerja(berkas):
    bj = Path(berkas)
    job = json.loads(bj.read_text(encoding="utf-8"))
    try:
        job["hasil"] = buat({"teks": job["teks"], "keluar": job["keluar"], "acuan": job["acuan"], "transkrip": job.get("transkrip"),
                             "ultimate": job.get("ultimate"), "gaya": job.get("gaya", "")})
        job["status"] = "selesai"
    except Exception as e:  # noqa: BLE001
        job.update(status="gagal", galat=str(e)[:300])
    bj.write_text(json.dumps(job, ensure_ascii=False), encoding="utf-8")


def server_mcp(akar):
    kerja_dir(akar)
    for baris in sys.stdin:
        try:
            m = json.loads(baris)
        except ValueError:
            continue
        mid, metode, p = m.get("id"), m.get("method"), m.get("params") or {}
        if mid is None:
            continue
        try:
            if metode == "initialize":
                r = {"protocolVersion": p.get("protocolVersion", "2025-06-18"), "capabilities": {"tools": {}},
                     "serverInfo": {"name": "suara-klon-adalocal", "version": "1.0.0"}}
            elif metode == "tools/list":
                r = {"tools": ALAT}
            elif metode == "tools/call":
                r = panggil_alat(p.get("name", ""), p.get("arguments") or {}, akar)
            else:
                sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": "metode tak dikenal"}}) + "\n")
                sys.stdout.flush()
                continue
        except Exception as e:  # noqa: BLE001
            r = hasil({"berhasil": False, "kesimpulan": str(e)[:300]}, True)
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": mid, "result": r}, ensure_ascii=False) + "\n")
        sys.stdout.flush()


def cli_buat(arg):
    teks = Path(arg[0]).read_text(encoding="utf-8")
    keluar = arg[1]
    opsi = {arg[i]: (arg[i + 1] if i + 1 < len(arg) and not arg[i + 1].startswith("--") else True) for i in range(2, len(arg)) if arg[i].startswith("--")}
    folder = Path(opsi.get("--folder") or (Path.home() / "adaLOCAL"))
    acuan, transkrip = (acuan_dari_nama(kerja_dir(folder), opsi["--suara"]) if "--suara" in opsi else (opsi.get("--acuan"), opsi.get("--transkrip")))
    r = buat({"teks": teks, "keluar": keluar, "acuan": str(acuan) if acuan else None, "transkrip": transkrip, "ultimate": "--ultimate" in opsi,
              "gaya": opsi.get("--gaya", "") if isinstance(opsi.get("--gaya"), str) else ""})
    print(json.dumps(r, ensure_ascii=False))


def periksa():
    p = jalur_model()
    print("model:", p or "BELUM ADA")
    print("gpu:", gpu() or "tidak terdeteksi (CPU = sangat lambat)")
    try:
        import torch
        print("cuda:", torch.cuda.is_available())
    except Exception as e:  # noqa: BLE001
        print("torch galat:", e)
        return 1
    return 0 if p else 1


if __name__ == "__main__":
    for _s in (sys.stdin, sys.stdout, sys.stderr):
        _s.reconfigure(encoding="utf-8")
    a = sys.argv[1:]
    if a[:1] == ["--check"]:
        sys.exit(periksa())
    if a[:1] == ["--server"]:
        server_latar()
    elif a[:1] == ["--pekerja"] and len(a) > 1:
        pekerja(a[1])
    elif a[:1] == ["--buat"] and len(a) > 2:
        cli_buat(a[1:])
    elif a and not a[0].startswith("--"):
        server_mcp(a[0])
    else:
        print(__doc__)
        sys.exit(2)
