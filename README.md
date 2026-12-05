# Optimasi Muatan Logistik Darurat Bencana di Indonesia Menggunakan 0/1 Knapsack Problem

<div align="center">
  <a href="https://youtu.be/SKeNo8tIzi4" target="_blank">
    <img src="https://img.youtube.com/vi/SKeNo8tIzi4/sddefault.jpg" alt="Video Presentasi - Optimasi Muatan Logistik Darurat Bencana Menggunakan 0/1 Knapsack Problem" width="640" />
  </a>
  <p><em>Klik gambar di atas untuk menonton video presentasi di YouTube (<a href="https://youtu.be/SKeNo8tIzi4">https://youtu.be/SKeNo8tIzi4</a>)</em></p>
</div>

Repositori ini merupakan dokumentasi **Final Project** mata kuliah **Desain dan Analisis Algoritma (DAA)** yang membandingkan kinerja algoritma *Greedy* (Standar & Termodifikasi), *Dynamic Programming* (DP 2D), dan *Branch and Bound* (B&B dengan *Dantzig upper bound* $U_1$) pada *0/1 Knapsack Problem* (0/1 KP) untuk optimasi muatan logistik tanggap darurat bencana di Indonesia.

---

## Anggota Kelompok

| No | Nama Lengkap | NIM |
| :-: | :--- | :--- |
| 1 | `Imam Alfandiyansa` | `L0125047` |
| 2 | `Tangguh Reksa Hfiy` | `L0125132` |
| 3 | `Muhammad Haarith An’amta` | `L0125108` |
| 4 | `Danendra Yafi Sadono` | `L0125038` |

---

## Jurnal Target

* **Nama Jurnal:** *ITSMART: Jurnal Ilmiah Teknologi dan Informasi* (Universitas Sebelas Maret)
* **Tautan Portal:** https://jurnal.uns.ac.id/itsmart
* **ISSN / E-ISSN:** 2301-7201 / 2541-5689
* **Biaya Publikasi:** Gratis

---

## Struktur Repositori

Struktur folder dan berkas di dalam repositori ini disusun agar seluruh komponen pengumpulan (*Source Code*, *Artikel*, dan *Slide Presentasi*) beserta data hasil eksperimen dan literatur referensi mudah diperiksa:

```text
DAA-01KP-Logistik-Bencana/
├── README.md                                          # Halaman utama repositori
├── target_jurnal.txt                                  # Tautan jurnal target (ITSMART UNS)
├── artikel/                                           # Kumpulan literatur referensi (11 berkas PDF)
├── paper/
│   ├── Final.docx                                     # Naskah artikel ilmiah (format Word ITSMART)
│   └── Final.pdf                                      # Versi PDF naskah artikel ilmiah
├── result/
│   ├── hasil_jalur_a.csv                              # Data aktual Jalur A (23 item logistik BNPB)
│   ├── hasil_jalur_b.csv                              # Data aktual Jalur B1 (3 kelas korelasi)
│   ├── hasil_jalur_b2_skala_w.csv                     # Data aktual Jalur B2 (uji skala kapasitas W)
│   ├── output.txt                                     # Log terminal lengkap & hasil validasi silang
│   └── grafik/
│       ├── gambar_1_jalur_a.png                       # Grafik nilai prioritas (Z) & utilisasi Jalur A
│       ├── gambar_2_gap_korelasi.png                  # Grafik optimality gap Greedy per kelas korelasi
│       ├── gambar_3_runtime_korelasi.png              # Grafik runtime skala log (Jalur B1)
│       └── gambar_4_skala_w.png                       # Grafik sensitivitas waktu & memori terhadap W
├── slide/
│   └── Presentasi_Knapsack_Logistik_Darurat.pptx      # Berkas slide presentasi
└── src/
    └── eksperimen_kp_logistik.py                      # Skrip utama 4 algoritma + benchmark Jalur A & B
```

---

## Ringkasan Eksperimen & Temuan Utama

Pengujian dilakukan menggunakan **Python 3.14.4** pada **Lenovo ThinkPad T480** (Intel Core i5-8350U @ 1,70 GHz, 8 *core* logis, RAM 14 GiB, Linux kernel 7.0.0-44-generic) dengan `seed = 42`.

1. **Jalur A (Simulasi Logistik Darurat Indonesia, $n = 23$, $W \in \{50, 150, 500, 1000, 1500\}\text{ kg}$):**
   * *Greedy* standar dan termodifikasi selalu menghasilkan *optimality gap* sebesar $0,25\%$–$16,94\%$ (terburuk pada moda motor $50\text{ kg}$: $Z = 206$ vs $Z^* = 248$).
   * B&B ($U_1$) menyamai optimalitas eksak DP 2D dalam $0,055$–$0,170\text{ ms}$ (hingga $18,7\times$ lebih cepat dari DP 2D) dengan memori $\le 2,13\text{ KB}$, serta menemukan solusi optimum $15\text{ kg}$ lebih ringan pada skenario pesawat *caravan* ($W_4 = 1.000\text{ kg}$).
2. **Jalur B1 (*Benchmark* 3 Kelas Korelasi Martello & Toth, $n \in \{20, 50, 100, 200\}$):**
   * B&B tuntas $100\%$ pada kelas *uncorrelated* dan *weakly correlated* ($2,61$–$5,01\text{ ms}$ di $n = 200$), namun mengalami *timeout* $5\text{ detik}$ pada $2/3$ instans *strongly correlated* ($n \ge 100$) dengan $> 1,5\text{ juta}$ simpul, di mana DP 2D tetap tuntas stabil ($385,83\text{ ms}$ di $n = 100$).
3. **Jalur B2 (Uji Sensitivitas Skala Kapasitas $W$, $n = 40$, $k \in \{1\times, 10\times, 100\times, 1000\times\}$):**
   * Kenaikan $W$ sebesar $10\times$ meningkatkan waktu DP 2D sebesar $9,43\times$ dan puncak memori tepat $10,00\times$ ($8,49\text{ MB} \to 84,87\text{ MB}$) hingga terhenti oleh batas memori pada $k \ge 100\times$, sedangkan B&B tetap invarian pada $562$ simpul, $11,20\text{ KB}$, dan $0,90$–$1,26\text{ ms}$.

---

## Cara Menjalankan Ulang Eksperimen

```bash
python3 src/eksperimen_kp_logistik.py
```

Skrip hanya memakai pustaka standar Python dan otomatis melakukan validasi silang (`assert`) sebelum mengekspor ketiga file CSV hasil eksperimen (`hasil_jalur_a.csv`, `hasil_jalur_b.csv`, dan `hasil_jalur_b2_skala_w.csv`). Jika `matplotlib` terpasang, skrip juga secara opsional menghasilkan grafik PNG.

---

## Lisensi & Catatan Reprodusibilitas

Kode eksperimen ini bersifat terbuka untuk keperluan akademik. Jenis 23 item bantuan pada Jalur A merujuk pada data resmi BNPB (2025) dan standar kebutuhan dasar Perka BNPB No. 7 Tahun 2008, sementara parameter bobot per *lot* ($w_i$) dan skor prioritas ($v_i$) merupakan parameter simulasi terkalibrasi sebagaimana dijelaskan secara transparan di dalam naskah artikel.
