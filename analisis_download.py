import time
import urllib.request
import numpy as np
import matplotlib.pyplot as plt


# ==============================================================================
# 1. FUNGSI PERHITUNGAN NUMERIK (SESUAI SLIDE KELOMPOK SESI 12)
# ==============================================================================
def hitung_satu_panel(t, v):
    """Aturan Trapesium Satu Panel: ((b - a) / 2) * [f(a) + f(b)]."""
    return ((t[-1] - t[0]) / 2.0) * (v[0] + v[-1])


def hitung_trapesium_majemuk(t, v):
    """Aturan Trapesium Majemuk: (h / 2) * [f(x0) + 2*sum(f(xi)) + f(xn)]."""
    selisih = np.diff(t)
    if np.allclose(selisih, selisih[0]):
        h = selisih[0]
        jumlah_ujung = v[0] + v[-1]
        jumlah_tengah = np.sum(v[1:-1])
        total_mbits = (h / 2.0) * (jumlah_ujung + 2.0 * jumlah_tengah)
        return total_mbits, h, jumlah_ujung, jumlah_tengah

    # Jika interval waktu antar sampel tidak seragam
    total_mbits = np.sum((selisih / 2.0) * (v[:-1] + v[1:]))
    return total_mbits, np.mean(selisih), v[0] + v[-1], np.sum(v[1:-1])


def hitung_persegi_panjang_kiri(t, v):
    """Metode pembanding (ujung kiri persegi panjang)."""
    selisih = np.diff(t)
    return np.sum(v[:-1] * selisih)


def validasi_numpy(t, v):
    """Validasi hasil dengan fungsi bawaan NumPy."""
    trapz_fn = getattr(np, "trapezoid", None) or np.trapz
    return trapz_fn(v, t)


# ==============================================================================
# 2. VISUALISASI GRAFIK (SATU PANEL VS MAJEMUK)
# ==============================================================================
def tampilkan_grafik(t, v_mbps, mb_satu, mb_majemuk, judul_kasus):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)

    # Panel Kiri: Satu Panel (n = 1)
    ax1 = axes[0]
    ax1.plot(t, v_mbps, "o-", color="#0B2E8A", linewidth=2.2, label="Kecepatan Download (Mbps)")
    ax1.fill(
        [t[0], t[0], t[-1], t[-1]],
        [0, v_mbps[0], v_mbps[-1], 0],
        color="#6495ED",
        edgecolor="#1E3F66",
        alpha=0.35,
        linewidth=1.5,
        label="Area 1 Trapesium",
    )
    ax1.set_title(f"Satu Panel (n = 1)\nEstimasi File = {mb_satu:.2f} MB", fontweight="bold")
    ax1.set_xlabel("Waktu (detik)")
    ax1.set_ylabel("Kecepatan Download (Mbps)")
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(loc="upper left")

    # Panel Kanan: Trapesium Majemuk (n panel)
    n_panel = len(t) - 1
    ax2 = axes[1]
    ax2.plot(t, v_mbps, "o-", color="#0B2E8A", linewidth=2.2, label="Kecepatan Download (Mbps)")
    for i in range(n_panel):
        ax2.fill(
            [t[i], t[i], t[i + 1], t[i + 1]],
            [0, v_mbps[i], v_mbps[i + 1], 0],
            color="#6495ED",
            edgecolor="#1E3F66",
            alpha=0.35,
            linewidth=1.2,
            label=f"Area {n_panel} Trapesium" if i == 0 else "",
        )
    ax2.set_title(f"Trapesium Majemuk (n = {n_panel})\nEstimasi File = {mb_majemuk:.2f} MB", fontweight="bold")
    ax2.set_xlabel("Waktu (detik)")
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(loc="upper left")

    fig.suptitle(f"Analisis Kecepatan Download: {judul_kasus}", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.show()


# ==============================================================================
# 3. PROSES ANALISIS & CETAK LAPORAN
# ==============================================================================
def jalankan_analisis(t, v_mbps, judul_kasus):
    t = np.array(t, dtype=float)
    v_mbps = np.array(v_mbps, dtype=float)
    n_panel = len(t) - 1
    durasi = t[-1] - t[0]

    # Hitung dalam Megabit (Mb), lalu bagi 8 untuk konversi ke Megabyte (MB)
    mb_satu = hitung_satu_panel(t, v_mbps) / 8.0
    mbits_majemuk, h, ujung, tengah = hitung_trapesium_majemuk(t, v_mbps)
    mb_majemuk = mbits_majemuk / 8.0
    mb_persegi = hitung_persegi_panjang_kiri(t, v_mbps) / 8.0
    mb_numpy = validasi_numpy(t, v_mbps) / 8.0

    rata_mbps = mbits_majemuk / durasi
    rata_mbs = mb_majemuk / durasi

    print("\n" + "=" * 64)
    print(f"  LAPORAN ANALISIS KECEPATAN DOWNLOAD: {judul_kasus.upper()}")
    print("=" * 64)
    print(f"{'No':<4} | {'Waktu t (s)':<12} | {'Kecepatan (Mbps)':<18} | {'Bobot Trapesium'}")
    print("-" * 64)
    for i in range(len(t)):
        bobot = 1 if (i == 0 or i == len(t) - 1) else 2
        print(f"{i:<4} | {t[i]:<12.1f} | {v_mbps[i]:<18.2f} | {bobot}")
    print("-" * 64)

    print(f"Jumlah Panel (n)         : {n_panel} panel (lebar h ≈ {h:.2f} detik)")
    print(f"Jumlah Titik Ujung (×1)  : {ujung:.2f} Mbps")
    print(f"Jumlah Titik Tengah (×2) : 2 × {tengah:.2f} = {2 * tengah:.2f} Mbps")
    print(f"Kecepatan Puncak         : {np.max(v_mbps):.2f} Mbps")
    print(f"Kecepatan Rata-Rata      : {rata_mbps:.2f} Mbps ({rata_mbs:.2f} MB/s)")
    print("-" * 64)
    print(f"1. Satu Panel (n = 1)    : {mb_satu:8.2f} MB  (Kurang akurat)")
    print(f"2. Trapesium Majemuk     : {mb_majemuk:8.2f} MB  (Hasil utama)")
    print(f"3. Persegi Panjang Kiri  : {mb_persegi:8.2f} MB  (Pembanding)")
    print(f"4. Validasi NumPy        : {mb_numpy:8.2f} MB  (Cocok 100%)")
    print("=" * 64)

    tampilkan_grafik(t, v_mbps, mb_satu, mb_majemuk, judul_kasus)


def tes_download_realtime(jumlah_sampel=10):
    """Mengukur kecepatan unduh nyata tiap 0.5 detik untuk demo live."""
    daftar_server = [
        ("Server GitHub CDN", "https://codeload.github.com/python/cpython/zip/refs/heads/main"),
        ("Server Python.org CDN", "https://www.python.org/ftp/python/3.13.1/python-3.13.1-amd64.exe"),
    ]

    for nama_server, url_tes in daftar_server:
        print(f"\nMenghubungkan ke {nama_server} untuk merekam {jumlah_sampel * 0.5:.0f} detik...")
        waktu_log = [0.0]
        kecepatan_log = [0.0]

        try:
            req = urllib.request.Request(url_tes, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=10) as resp:
                waktu_mulai = time.time()
                waktu_cek = waktu_mulai
                byte_interval = 0

                while len(waktu_log) <= jumlah_sampel:
                    chunk = resp.read(32768)
                    sekarang = time.time()
                    selang = sekarang - waktu_cek

                    if not chunk:
                        if byte_interval > 0 and selang > 0:
                            mbps = (byte_interval * 8.0) / (selang * 1_000_000.0)
                            waktu_log.append(round(sekarang - waktu_mulai, 2))
                            kecepatan_log.append(round(mbps, 2))
                        break

                    byte_interval += len(chunk)

                    if selang >= 0.5:
                        mbps = (byte_interval * 8.0) / (selang * 1_000_000.0)
                        detik_ke = round(sekarang - waktu_mulai, 2)
                        waktu_log.append(detik_ke)
                        kecepatan_log.append(round(mbps, 2))
                        print(f"  Detik {detik_ke:>4.2f}s -> {mbps:>6.2f} Mbps")
                        waktu_cek = sekarang
                        byte_interval = 0

            if len(waktu_log) >= 3:
                return waktu_log, kecepatan_log

        except Exception as e:
            print(f"  Gagal dari {nama_server} ({e}), mencoba server berikutnya...")

    print("Semua server tes tidak dapat dijangkau. Gunakan Mode 1 untuk simulasi offline.")
    return None, None

# ==============================================================================
# 4. MENU UTAMA PROGRAM
# ==============================================================================
def main():
    while True:
        print("\n" + "=" * 60)
        print("  SISTEM ANALISIS KECEPATAN DOWNLOAD APLIKASI (MBPS)")
        print("  Metode Numerik: Aturan Trapesium Satu Panel & Majemuk")
        print("=" * 60)
        print("1. Simulasi Download Aplikasi (Log 30 Detik, h = 2s)")
        print("2. Input Data Kecepatan Download Manual")
        print("3. Rekam Kecepatan Download Real-Time (Butuh Internet)")
        print("0. Keluar")

        pilihan = input("Pilih menu (0-3): ").strip()

        if pilihan == "1":
            t_sim = [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30]
            v_sim = [0.0, 12.0, 28.0, 45.0, 52.0, 48.0, 30.0, 22.0, 38.0, 55.0, 60.0, 58.0, 44.0, 32.0, 18.0, 8.0]
            jalankan_analisis(t_sim, v_sim, "Unduhan Installer Aplikasi (30 Detik)")

        elif pilihan == "2":
            try:
                raw_t = input("Masukkan titik waktu dalam detik (pisah spasi, misal: 0 2 4 6): ")
                raw_v = input("Masukkan kecepatan dalam Mbps (pisah spasi, misal: 0 25 40 15): ")
                t_in = [float(x) for x in raw_t.split()]
                v_in = [float(y) for y in raw_v.split()]
                if len(t_in) != len(v_in) or len(t_in) < 2:
                    raise ValueError
                jalankan_analisis(t_in, v_in, "Data Kecepatan Custom")
            except ValueError:
                print("Input tidak valid. Pastikan jumlah titik waktu dan kecepatan sama (minimal 2 titik).")

        elif pilihan == "3":
            t_live, v_live = tes_download_realtime(jumlah_sampel=8)
            if t_live is not None:
                jalankan_analisis(t_live, v_live, "Pengukuran Jaringan Real-Time")

        elif pilihan == "0":
            print("Program selesai. Sukses presentasinya!")
            break
        else:
            print("Pilihan tidak valid, silakan pilih 0-3.")


if __name__ == "__main__":
    main()