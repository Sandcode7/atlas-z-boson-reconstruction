# Mencari Z Boson dari Data Dimuon

Aplikasi web interaktif (Streamlit) untuk belajar bagaimana Z boson dikenali dari dua muon hasil luruhannya, lewat perhitungan massa invarian.

> **Catatan:** data di aplikasi ini adalah **data simulasi** bergaya ATLAS Open Data (dibangkitkan dengan `numpy`), bukan data eksperimen asli. Proyek ini untuk pembelajaran.

## Proses yang dipelajari

```
Z  ->  mu+  +  mu-
```

Z boson meluruh terlalu cepat untuk terlihat langsung. Yang terekam detektor adalah dua muon, lalu massa induknya dihitung dengan:

$$M_{\ell\ell}^2 = 2\,p_{T1}\,p_{T2}\,\left[\cosh(\eta_1-\eta_2)-\cos(\phi_1-\phi_2)\right]$$

| Simbol | Arti |
|---|---|
| $p_T$ | momentum transversal muon [GeV] |
| $\eta$ | pseudorapidity |
| $\phi$ | sudut azimut [radian] |

Rumus ini menganggap muon tak bermassa.

## Isi aplikasi

1. Teori Z boson dan massa invarian
2. Hitungan 1 event langkah demi langkah, dengan input interaktif
3. Simulasi event sinyal dan background
4. Histogram massa invarian
5. Fitting puncak Z (Gaussian + eksponensial)
6. Diagram dan animasi peluruhan
7. Kesimpulan

## Parameter simulasi

| Parameter | Nilai |
|---|---|
| Sinyal | Gaussian, mean 91,2 GeV, sigma 2,5 GeV |
| Background | eksponensial, mulai 50 GeV, skala 35 GeV |
| Rentang massa | 50 sampai 130 GeV |
| Jumlah event (default) | 8000 sinyal, 4000 background (sebelum filter) |
| Random seed | 42 |

## Cara menjalankan

Butuh Python 3.

```bash
git clone https://github.com/Sandcode7/fisika-partikel.git
cd fisika-partikel
python -m pip install streamlit numpy pandas matplotlib scipy
python -m streamlit run app.py
```

Lalu buka <http://localhost:8501>.

## Contoh hasil (pengaturan default)

| Besaran | Hasil |
|---|---|
| Contoh 1 event | M_ll = 95,88 GeV (kandidat Z) |
| Massa puncak hasil fit | 91,187 ± 0,031 GeV |
| Sigma hasil fit | 2,483 ± 0,025 GeV |
| chi2 / ndf | 51,1 / 55 |
| Acuan PDG massa Z | 91,1876 GeV |

Hasil fit dekat dengan 91,2 GeV karena nilai itu memang dimasukkan ke simulasi. Ini menguji metodenya, bukan pengukuran baru.

## Keterbatasan

- Lebar Z yang sebenarnya berbentuk Breit-Wigner (sekitar 2,5 GeV), di sini disederhanakan menjadi Gaussian.
- Background hanya dimodelkan sebagai eksponensial.
- Animasi bersifat skematik dan tidak sesuai skala.

## Teknologi

Python, Streamlit, NumPy, pandas, Matplotlib, SciPy
