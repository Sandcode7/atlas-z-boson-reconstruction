"""
Z boson dari data dimuon (simulasi bergaya ATLAS Open Data)

Instalasi (sekali saja):
    pip install streamlit numpy pandas matplotlib scipy

Menjalankan:
    streamlit run app.py
"""

import os
import tempfile

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.animation import FuncAnimation, PillowWriter
from scipy.optimize import curve_fit
from scipy.special import erf
from scipy.stats import chi2 as chi2_dist

# ------------------------------------------------------------
# Konstanta
# ------------------------------------------------------------
M_Z = 91.2                  # massa Z untuk simulasi [GeV]
M_Z_PDG = 91.1876           # nilai acuan PDG [GeV]
SIGMA_SIM = 2.5             # sebaran puncak simulasi [GeV]
M_MIN, M_MAX = 50.0, 130.0  # rentang massa [GeV]
BKG_SCALE = 35.0            # skala eksponensial background [GeV]
Z_LOW, Z_HIGH = 80.0, 102.0  # jendela kandidat Z [GeV]

WARNA_DATA = "#2a78d6"
WARNA_BKG = "#eb6834"
WARNA_Z = "#d62728"


# ------------------------------------------------------------
# Fungsi fisika
# ------------------------------------------------------------
def massa_invarian(pt1, eta1, phi1, pt2, eta2, phi2):
    """Massa invarian dua muon (dianggap tak bermassa)."""
    d_eta = eta1 - eta2
    d_phi = phi1 - phi2
    cosh_eta = np.cosh(d_eta)
    cos_phi = np.cos(d_phi)
    m2 = 2.0 * pt1 * pt2 * (cosh_eta - cos_phi)
    m2 = max(m2, 0.0)  # cegah nilai negatif kecil akibat pembulatan
    return d_eta, d_phi, cosh_eta, cos_phi, m2, np.sqrt(m2)


# ------------------------------------------------------------
# Simulasi
# ------------------------------------------------------------
@st.cache_data
def simulasi(n_sinyal, n_bkg):
    """Simulasi massa dimuon: sinyal Gaussian + background eksponensial."""
    np.random.seed(42)
    sinyal = np.random.normal(M_Z, SIGMA_SIM, n_sinyal)
    bkg = M_MIN + np.random.exponential(BKG_SCALE, n_bkg)

    df = pd.DataFrame({
        "M_ll [GeV]": np.concatenate([sinyal, bkg]),
        "jenis": ["Sinyal Z"] * n_sinyal + ["Background"] * n_bkg,
    })
    df = df[df["M_ll [GeV]"].between(M_MIN, M_MAX)]
    # Acak urutan supaya sinyal dan background tercampur seperti data asli
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    df.index += 1
    df.index.name = "event"
    return df


# ------------------------------------------------------------
# Animasi peluruhan
# ------------------------------------------------------------
@st.cache_data(max_entries=10)
def buat_animasi(pt1, eta1, phi1, pt2, eta2, phi2):
    """Buat GIF animasi dari arah dua muon pada 1 event."""
    massa = massa_invarian(pt1, eta1, phi1, pt2, eta2, phi2)[5]
    kandidat_z = Z_LOW <= massa <= Z_HIGH
    induk = "Z" if kandidat_z else "?"

    # Arah tiap muon dalam 3D (vektor satuan)
    muon = []
    for nama, pt, eta, phi, warna in [
        (r"$\mu^-$", pt1, eta1, phi1, "#2a78d6"),
        (r"$\mu^+$", pt2, eta2, phi2, "#eb6834"),
    ]:
        theta = 2 * np.arctan(np.exp(-eta))  # sudut terhadap berkas
        x = np.sin(theta) * np.cos(phi)
        y = np.sin(theta) * np.sin(phi)
        z = np.cos(theta)
        muon.append((nama, pt, phi, warna, x, y, z))

    # Jumlah frame tiap tahap
    n_datang, n_kilat, n_terbang, n_diam = 14, 6, 26, 14
    total = n_datang + n_kilat + n_terbang + n_diam

    fig, (kiri, kanan) = plt.subplots(1, 2, figsize=(10, 5.2))

    def gambar(f):
        for ax, judul in [(kiri, "Tampak depan (bidang x-y)"),
                          (kanan, "Tampak samping (bidang z-y)")]:
            ax.clear()
            ax.set_xlim(-1.25, 1.25)
            ax.set_ylim(-1.25, 1.25)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(judul, fontsize=11)

        # Lapisan detektor
        sudut = np.linspace(0, 2 * np.pi, 200)
        for r in (0.35, 0.65, 1.0):
            kiri.plot(r * np.cos(sudut), r * np.sin(sudut),
                      color="#bbbbbb", linewidth=1)
            kanan.plot([-1.15, 1.15], [r, r], color="#bbbbbb", linewidth=1)
            kanan.plot([-1.15, 1.15], [-r, -r], color="#bbbbbb", linewidth=1)
        kanan.axhline(0, color="#999999", linestyle=":", linewidth=1)

        if f < n_datang:
            # Tahap 1: dua proton saling mendekat
            jarak = 1.15 * (1 - f / n_datang)
            kanan.plot([-jarak, jarak], [0, 0], "o", color="#333333",
                       markersize=11)
            kiri.plot(0, 0, "o", color="#333333", markersize=11)
            teks = "1. Dua proton saling mendekat"
        elif f < n_datang + n_kilat:
            # Tahap 2: tumbukan dan peluruhan
            ukuran = 16 + 4 * (f - n_datang)
            for ax in (kiri, kanan):
                ax.plot(0, 0, "o", color="#d62728", markersize=ukuran,
                        alpha=0.6)
                ax.text(0, 0, induk, ha="center", va="center",
                        fontsize=14, color="white", fontweight="bold")
            teks = ("2. Z terbentuk lalu langsung meluruh" if kandidat_z
                    else "2. Tumbukan: induk tidak bisa dipastikan")
        else:
            # Tahap 3: muon terbang keluar
            maju = min(1.0, (f - n_datang - n_kilat + 1) / n_terbang)
            for nama, pt, phi, warna, x, y, z in muon:
                # Di tampak depan semua muon sampai ke lapisan terluar
                ux, uy = np.cos(phi), np.sin(phi)
                kiri.plot([0, maju * ux], [0, maju * uy], color=warna,
                          linewidth=2.5)
                kiri.plot(maju * ux, maju * uy, "o", color=warna,
                          markersize=8)
                kanan.plot([0, maju * z], [0, maju * y], color=warna,
                           linewidth=2.5)
                kanan.plot(maju * z, maju * y, "o", color=warna,
                           markersize=8)
                if maju == 1.0:
                    kiri.text(1.14 * ux, 1.14 * uy, nama, ha="center",
                              va="center", fontsize=15, color=warna)
                    kanan.text(1.14 * z, 1.14 * y, nama, ha="center",
                               va="center", fontsize=15, color=warna)
            teks = "3. Dua muon terbang menembus detektor"
            if maju == 1.0:
                teks = f"4. Hasil hitung: M_ll = {massa:.2f} GeV"

        fig.suptitle(teks, fontsize=14)

    animasi = FuncAnimation(fig, gambar, frames=total)
    with tempfile.TemporaryDirectory() as folder:
        berkas = os.path.join(folder, "animasi.gif")
        animasi.save(berkas, writer=PillowWriter(fps=12), dpi=90)
        with open(berkas, "rb") as fh:
            data_gif = fh.read()
    plt.close(fig)
    return data_gif


# ------------------------------------------------------------
# Model fit
# ------------------------------------------------------------
def komponen_sinyal(x, n_sig, mu, sigma, lebar_bin):
    """Jumlah event Gaussian di tiap bin (diintegralkan sepanjang bin)."""
    kiri = (x - lebar_bin / 2 - mu) / (np.sqrt(2) * sigma)
    kanan = (x + lebar_bin / 2 - mu) / (np.sqrt(2) * sigma)
    return n_sig * 0.5 * (erf(kanan) - erf(kiri))


def komponen_bkg(x, n_bkg, k, lebar_bin):
    """Jumlah event eksponensial di tiap bin, dinormalisasi pada 50-130 GeV."""
    kiri = x - lebar_bin / 2 - M_MIN
    kanan = x + lebar_bin / 2 - M_MIN
    norma = 1.0 - np.exp(-k * (M_MAX - M_MIN))
    return n_bkg * (np.exp(-k * kiri) - np.exp(-k * kanan)) / norma


def lakukan_fit(tengah, isi, lebar_bin):
    """Fit Gaussian + eksponensial memakai curve_fit."""
    def model(x, n_sig, mu, sigma, n_bkg, k):
        return (komponen_sinyal(x, n_sig, mu, sigma, lebar_bin)
                + komponen_bkg(x, n_bkg, k, lebar_bin))

    galat = np.where(isi > 0, np.sqrt(isi), 1.0)
    total = isi.sum()
    tebakan = [0.6 * total, 91.0, 3.0, 0.4 * total, 0.03]
    batas = ([0, 85, 0.5, 0, 0.001],
             [2 * total, 97, 10, 2 * total, 0.2])

    popt, pcov = curve_fit(
        model, tengah, isi, p0=tebakan, sigma=galat,
        absolute_sigma=True, bounds=batas, maxfev=20000,
    )
    return model, popt, np.sqrt(np.diag(pcov)), galat


def format_galat(nilai):
    """Tampilkan ketidakpastian; bila tidak terdefinisi beri keterangan."""
    if not np.isfinite(nilai) or nilai > 1e6:
        return "tidak terbatasi"
    return f"{nilai:.4f}"


# ============================================================
# Tampilan
# ============================================================
st.set_page_config(page_title="Z Boson dari Dimuon", layout="wide")

# ------------------------------------------------------------
# 1. Teori
# ------------------------------------------------------------
st.title("Mencari Z Boson dari Data Dimuon")
st.caption("SimulasiG ATLAS Open Data. Salah satu data eksperimen asli open source.")

st.header("1. Teori")

st.subheader("Apa itu Z boson?")
st.markdown(
    r"""
Gampangnya, Z boson itu partikel pembawa **gaya lemah** yang netral (muatan listrik nol),
dengan spin 1 dan massa sekitar **91,2 GeV** (hampir 100 kali massa proton).
Z ditemukan di CERN pada tahun 1983.

Di tumbukan proton-proton, salah satu cara Z terbentuk adalah quark dan
antiquark bertemu. Salah satu cara luruhnya:
"""
)
st.latex(r"q + \bar{q} \;\rightarrow\; Z \;\rightarrow\; \mu^{+} + \mu^{-}")

st.subheader("Kenapa Z tidak terlihat langsung?")
st.markdown(
    r"""
Soalnya umur Z cuma sekitar $3 \times 10^{-25}$ detik. Dia sudah meluruh jauh sebelum bisa
mencapai detektor, bahkan sebelum berpindah sejauh ukuran proton.
Yang kerekam detektor cuma **hasil luruhannya**, di sini dua muon
bermuatan berlawanan. Muon mudah dikenali karena mampu menembus kalorimeter
dan sampai ke spektrometer muon di lapisan terluar.
"""
)

st.subheader("Kenapa harus memakai massa invarian?")
st.markdown(
    r"""
Kuncinya: energi dan momentum itu kekal saat peluruhan, jadi jumlah energi dan momentum
kedua muon sama dengan energi dan momentum partikel induknya. Gabungan
"""
)
st.latex(r"M^2 = (E_1 + E_2)^2 - \left|\vec{p}_1 + \vec{p}_2\right|^2")
st.markdown(
    r"""
(satuan natural, $c = 1$) bernilai **sama di semua kerangka acuan**.
Artinya, sekencang apa pun Z bergerak saat meluruh, nilai $M$ yang dihitung dari
kedua muon tetap kembali ke massa Z. Energi atau momentum satu muon saja
berubah-ubah dari event ke event, sehingga tidak bisa dipakai sebagai penanda.
"""
)

st.subheader("Kenapa puncaknya di 91,2 GeV?")
st.markdown(
    r"""
Ya karena 91,2 GeV itu massa diam si Z. Pasangan muon yang berasal dari Z
menghasilkan $M_{\ell\ell}$ di sekitar angka itu. Puncaknya punya lebar karena:

1. **Lebar alami Z** sekitar 2,5 GeV (akibat umurnya yang sangat singkat,
   bentuk aslinya Breit-Wigner).
2. **Resolusi detektor**, karena pT, eta, dan phi tidak terukur sempurna.

Pada simulasi ini kedua efek disederhanakan menjadi satu **Gaussian** dengan
sigma 2,5 GeV. Perlu dicatat bahwa 2,5 GeV pada fisika sebenarnya adalah
lebar penuh Breit-Wigner, bukan sigma Gaussian.
"""
)

st.subheader("Rumus massa invarian dua muon")
st.latex(
    r"M_{\ell\ell}^2 = 2\,p_{T1}\,p_{T2}\,"
    r"\left[\cosh(\eta_1 - \eta_2) - \cos(\phi_1 - \phi_2)\right]"
)
st.latex(r"M_{\ell\ell} = \sqrt{M_{\ell\ell}^2}")
st.markdown(
    r"""
- $p_T$ : **momentum transversal**, komponen momentum yang tegak lurus arah
  berkas [GeV].
- $\eta$ : **pseudorapidity**, ukuran sudut terhadap berkas.
  $\eta = -\ln\tan(\theta/2)$. Nilai 0 berarti tegak lurus berkas, dan $|\eta|$
  makin besar berarti makin dekat ke arah berkas.
- $\phi$ : **sudut azimut** di bidang tegak lurus berkas [radian].

Rumus ini menganggap muon **tak bermassa**. Massa muon hanya 0,106 GeV, jauh
lebih kecil daripada momentumnya yang puluhan GeV.
"""
)

st.markdown("**Dari mana rumusnya?** Untuk partikel tak bermassa, E = |p|, sehingga:")
st.latex(r"M^2 = 2\,(E_1 E_2 - \vec{p}_1 \cdot \vec{p}_2)")
st.latex(
    r"""
\begin{aligned}
E &= p_T \cosh\eta \\
p_x &= p_T \cos\phi \\
p_y &= p_T \sin\phi \\
p_z &= p_T \sinh\eta
\end{aligned}
"""
)
st.markdown("Substitusi keempat persamaan itu menghasilkan rumus di atas.")

# ------------------------------------------------------------
# 2. Satu event
# ------------------------------------------------------------
st.header("2. Membedah 1 Event Langkah demi Langkah")

kol1, kol2 = st.columns(2)
with kol1:
    st.markdown("**Muon 1**")
    pt1 = st.number_input("pT1 [GeV]", min_value=0.1, value=45.0, step=1.0)
    eta1 = st.number_input("eta1", min_value=-5.0, max_value=5.0,
                           value=0.50, step=0.10, format="%.2f")
    phi1 = st.number_input("phi1 [rad]", min_value=-3.1416, max_value=3.1416,
                           value=1.00, step=0.10, format="%.2f")
with kol2:
    st.markdown("**Muon 2**")
    pt2 = st.number_input("pT2 [GeV]", min_value=0.1, value=42.0, step=1.0)
    eta2 = st.number_input("eta2", min_value=-5.0, max_value=5.0,
                           value=-0.40, step=0.10, format="%.2f")
    phi2 = st.number_input("phi2 [rad]", min_value=-3.1416, max_value=3.1416,
                           value=-2.10, step=0.10, format="%.2f")

d_eta, d_phi, cosh_eta, cos_phi, m2, m = massa_invarian(
    pt1, eta1, phi1, pt2, eta2, phi2
)

st.markdown("**Langkah 1: selisih eta**")
st.latex(rf"""
\begin{{aligned}}
\Delta\eta &= \eta_1 - \eta_2 \\
           &= {eta1:.2f} - ({eta2:.2f}) \\
           &= {d_eta:.4f}
\end{{aligned}}
""")

st.markdown("**Langkah 2: selisih phi**")
st.latex(rf"""
\begin{{aligned}}
\Delta\phi &= \phi_1 - \phi_2 \\
           &= {phi1:.2f} - ({phi2:.2f}) \\
           &= {d_phi:.4f} \text{{ rad}}
\end{{aligned}}
""")

st.markdown("**Langkah 3: cosh dari selisih eta**")
st.latex(rf"""
\begin{{aligned}}
\cosh(\Delta\eta) &= \cosh({d_eta:.4f}) \\
                  &= {cosh_eta:.6f}
\end{{aligned}}
""")

st.markdown("**Langkah 4: cos dari selisih phi**")
st.latex(rf"""
\begin{{aligned}}
\cos(\Delta\phi) &= \cos({d_phi:.4f}) \\
                 &= {cos_phi:.6f}
\end{{aligned}}
""")

st.markdown("**Langkah 5: massa invarian kuadrat**")
st.latex(rf"""
\begin{{aligned}}
M_{{\ell\ell}}^2 &= 2 \times p_{{T1}} \times p_{{T2}} \times
                   [\cosh(\Delta\eta) - \cos(\Delta\phi)] \\
               &= 2 \times {pt1:.2f} \times {pt2:.2f} \times
                   [{cosh_eta:.6f} - ({cos_phi:.6f})] \\
               &= {2 * pt1 * pt2:.2f} \times {cosh_eta - cos_phi:.6f} \\
               &= {m2:.2f} \text{{ GeV}}^2
\end{{aligned}}
""")

st.markdown("**Langkah 6: akar**")
st.latex(rf"""
\begin{{aligned}}
M_{{\ell\ell}} &= \sqrt{{{m2:.2f}}} \\
             &= {m:.2f} \text{{ GeV}}
\end{{aligned}}
""")

if Z_LOW <= m <= Z_HIGH:
    st.success(
        f"M_ll = {m:.2f} GeV berada di rentang 80-102 GeV: **kandidat Z boson**."
    )
else:
    st.warning(
        f"M_ll = {m:.2f} GeV di luar rentang 80-102 GeV: "
        "**kemungkinan background**."
    )

st.markdown(
    """
**Penjelasan:**

- Muon yang arahnya berlawanan di bidang transversal (selisih phi mendekati
  3,14 rad) membuat cos bernilai sekitar -1, sehingga massanya besar.
- Selisih eta yang besar membuat cosh besar, sehingga massa juga naik.
- Selisih phi di luar -3,14 sampai 3,14 tidak mengubah hasil, karena cos
  bersifat periodik.
- Satu event **tidak bisa membuktikan** asalnya dari Z. Background juga bisa
  kebetulan jatuh di 80-102 GeV. Buktinya baru muncul secara statistik.
"""
)

# ------------------------------------------------------------
# 3. Simulasi
# ------------------------------------------------------------
st.header("3. Simulasi Data")

n_sinyal = st.slider("Jumlah event sinyal Z", 1000, 20000, 8000, step=500)
n_bkg = st.slider("Jumlah event background", 0, 20000, 4000, step=500)
n_bins = st.slider("Jumlah bins histogram", 20, 150, 60)

df = simulasi(n_sinyal, n_bkg)
n_sig_lolos = int((df["jenis"] == "Sinyal Z").sum())
n_bkg_lolos = int((df["jenis"] == "Background").sum())

c1, c2, c3 = st.columns(3)
c1.metric("Total event (50-130 GeV)", f"{len(df):,}")
c2.metric("Sinyal lolos filter", f"{n_sig_lolos:,}")
c3.metric("Background lolos filter", f"{n_bkg_lolos:,}")

st.markdown("**20 data pertama**")
st.dataframe(df.head(20).style.format({"M_ll [GeV]": "{:.3f}"}))

st.markdown(
    f"""
**Beda sinyal dan background:**

| | Sinyal | Background |
|---|---|---|
| Asal | Z meluruh ke dua muon | Proses lain yang menghasilkan dimuon |
| Contoh | Z ke mu+ mu- | Drell-Yan lewat foton virtual, pasangan top, quark berat |
| Model simulasi | Gaussian (mean {M_Z}, sigma {SIGMA_SIM}) | Eksponensial (skala {BKG_SCALE:.0f} GeV) |
| Bentuk | Puncak sempit | Menurun mulus, tanpa puncak |

Jumlah lolos filter bisa lebih kecil daripada nilai slider, karena sebagian
ekor eksponensial berada di atas 130 GeV. Label "jenis" hanya ada di simulasi.
Pada data asli, kita **tidak tahu** asal tiap event.
"""
)

# ------------------------------------------------------------
# 4. Histogram
# ------------------------------------------------------------
st.header("4. Histogram Massa Invarian")

tepi = np.linspace(M_MIN, M_MAX, n_bins + 1)
tengah = 0.5 * (tepi[:-1] + tepi[1:])
lebar_bin = tepi[1] - tepi[0]
isi_total, _ = np.histogram(df["M_ll [GeV]"], bins=tepi)
isi_bkg, _ = np.histogram(df.loc[df["jenis"] == "Background", "M_ll [GeV]"],
                          bins=tepi)

fig, ax = plt.subplots(figsize=(10, 5.5))
ax.stairs(isi_total, tepi, color=WARNA_DATA, linewidth=1.8,
          label="Data total (sinyal + background)")
ax.stairs(isi_bkg, tepi, color=WARNA_BKG, fill=True, alpha=0.55,
          label="Background")
ax.axvline(M_Z, color=WARNA_Z, linestyle="--", linewidth=1.5,
           label="Massa Z = 91.2 GeV")
ax.set_xlabel(r"Massa invarian dimuon $M_{\ell\ell}$ [GeV]")
ax.set_ylabel("Jumlah event")
ax.set_title(r"Distribusi massa invarian $\mu^+\mu^-$ (simulasi)")
ax.set_xlim(M_MIN, M_MAX)
ax.grid(alpha=0.3)
ax.legend()
fig.tight_layout()
st.pyplot(fig)
plt.close(fig)

st.markdown(
    f"""
**Cara membaca grafik:**

- Sumbu x adalah massa invarian, sumbu y adalah jumlah event di tiap bin
  (lebar bin saat ini {lebar_bin:.2f} GeV).
- Area oranye adalah background, menurun mulus.
- Garis biru adalah data total, yaitu yang terlihat di eksperimen.
- Garis merah putus-putus menandai massa Z.

**Kenapa puncak itu bukti Z boson?** Pasangan muon acak menghasilkan massa yang
menyebar mulus. Penumpukan di satu nilai berarti banyak pasangan muon berasal
dari **satu jenis partikel induk dengan massa tertentu**. Nilainya cocok dengan
massa Z. Pada eksperimen nyata, kelebihan event itu juga diuji signifikansi
statistiknya. Di sini puncaknya muncul karena memang kita masukkan ke simulasi,
jadi grafik ini menunjukkan **metodenya**, bukan penemuan baru.
"""
)

# ------------------------------------------------------------
# 5. Fitting
# ------------------------------------------------------------
st.header("5. Fitting Puncak Z")

st.markdown("Model: **Gaussian (sinyal) + eksponensial (background)**")
st.latex(
    r"f(m) = N_S\,\frac{1}{\sigma\sqrt{2\pi}}"
    r"\,e^{-\frac{(m-\mu)^2}{2\sigma^2}}"
    r" \;+\; N_B\,\frac{k\,e^{-k(m-50)}}{1-e^{-80k}}"
)
st.markdown("Model diintegralkan pada setiap bin agar lebar bin tidak membiaskan sigma.")

try:
    model, popt, perr, galat = lakukan_fit(tengah, isi_total.astype(float),
                                           lebar_bin)
except (RuntimeError, ValueError) as e:
    st.error(f"Fit gagal: {e}. Coba ubah jumlah bins atau jumlah event.")
    st.stop()

N_S, mu, sigma, N_B, k = popt

x_halus = np.linspace(M_MIN, M_MAX, 800)
kurva_total = model(x_halus, *popt)
kurva_bkg = komponen_bkg(x_halus, N_B, k, lebar_bin)
kurva_sig = komponen_sinyal(x_halus, N_S, mu, sigma, lebar_bin)
pull = (isi_total - model(tengah, *popt)) / galat

fig2, (atas, bawah) = plt.subplots(
    2, 1, figsize=(10, 7.5), sharex=True,
    gridspec_kw={"height_ratios": [3, 1]},
)
atas.errorbar(tengah, isi_total, yerr=np.sqrt(isi_total), fmt="o",
              color="black", markersize=3.5, capsize=2, linewidth=1,
              label=r"Data ($\pm\sqrt{N}$)")
atas.plot(x_halus, kurva_total, color=WARNA_DATA, linewidth=2,
          label="Fit total")
atas.plot(x_halus, kurva_sig, color="#1baf7a", linewidth=1.8,
          linestyle="-.", label="Komponen sinyal (Gaussian)")
atas.plot(x_halus, kurva_bkg, color=WARNA_BKG, linewidth=1.8,
          linestyle=":", label="Komponen background (eksponensial)")
atas.axvline(M_Z, color=WARNA_Z, linestyle="--", linewidth=1.2,
             label="Massa Z = 91.2 GeV")
atas.set_ylabel("Jumlah event")
atas.set_title("Fit puncak Z")
atas.grid(alpha=0.3)
atas.legend()

bawah.axhline(0, color="gray", linewidth=1)
bawah.plot(tengah, pull, "o", color="black", markersize=3.5)
bawah.set_ylabel("(data - fit) / galat")
bawah.set_xlabel(r"Massa invarian dimuon $M_{\ell\ell}$ [GeV]")
bawah.set_xlim(M_MIN, M_MAX)
bawah.grid(alpha=0.3)

fig2.tight_layout()
st.pyplot(fig2)
plt.close(fig2)

st.subheader("Hasil fit")
hasil = pd.DataFrame({
    "Parameter": ["Jumlah sinyal N_S", "Massa puncak mu [GeV]",
                  "Lebar sigma [GeV]", "Jumlah background N_B",
                  "Kemiringan k [1/GeV]"],
    "Hasil fit": [f"{N_S:.0f}", f"{mu:.3f}", f"{sigma:.3f}",
                  f"{N_B:.0f}", f"{k:.4f}"],
    "Ketidakpastian": [format_galat(perr[0]), format_galat(perr[1]),
                       format_galat(perr[2]), format_galat(perr[3]),
                       format_galat(perr[4])],
    "Nilai simulasi": [f"{n_sig_lolos}", f"{M_Z}", f"{SIGMA_SIM}",
                       f"{n_bkg_lolos}", f"{1 / BKG_SCALE:.4f}"],
})
st.dataframe(hasil, hide_index=True)

chi2 = float(np.sum(pull ** 2))
ndf = len(tengah) - len(popt)
p_value = chi2_dist.sf(chi2, ndf)

st.subheader("Massa Z terukur vs nilai acuan PDG")
galat_mu = perr[1]
selisih = mu - M_Z_PDG

g1, g2, g3, g4 = st.columns(4)
g1.metric("Massa Z terukur [GeV]", f"{mu:.3f} +- {galat_mu:.3f}")
g2.metric("Acuan PDG [GeV]", f"{M_Z_PDG:.4f}")
g3.metric("Selisih [GeV]", f"{selisih:+.4f}")
g4.metric("Sigma fit [GeV]", f"{sigma:.3f} +- {perr[2]:.3f}")

st.markdown(
    f"""
**Artinya apa?** Selisih hasil kita dengan PDG adalah
**{abs(selisih) / galat_mu:.1f} kali error**. Kalau di bawah kira-kira 2 kali,
hasilnya masih cocok. Ingat, simulasi ini memakai massa {M_Z} GeV, dan error
di sini hanya error statistik. Pengukuran asli juga punya error sistematik
(misalnya kalibrasi momentum muon).

**Makin banyak event, makin kecil error.** Kira-kira error massa sebanding
dengan sigma dibagi akar jumlah sinyal:
"""
)
st.latex(rf"""
\begin{{aligned}}
\text{{error}}(\mu) &\approx \frac{{\sigma}}{{\sqrt{{N_S}}}} \\
&= \frac{{{sigma:.3f}}}{{\sqrt{{{N_S:.0f}}}}} \\
&= {sigma / np.sqrt(N_S):.3f} \text{{ GeV}}
\end{{aligned}}
""")
st.markdown(
    "Jadi kalau sinyal diperbanyak 4 kali, error jadi kira-kira setengahnya. "
    "Coba geser slider sinyal dan lihat sendiri. Error hasil fit biasanya "
    "sedikit lebih besar dari perkiraan ini karena ada background."
)

f1, f2, f3 = st.columns(3)
f1.metric("chi2 / ndf", f"{chi2:.1f} / {ndf}")
f2.metric("chi2 tereduksi", f"{chi2 / ndf:.2f}")
f3.metric("p-value", f"{p_value:.3f}")

# Perkiraan S / sqrt(B) di jendela mu +/- 2 sigma
jendela = (tengah >= mu - 2 * sigma) & (tengah <= mu + 2 * sigma)
S = komponen_sinyal(tengah[jendela], N_S, mu, sigma, lebar_bin).sum()
B = komponen_bkg(tengah[jendela], N_B, k, lebar_bin).sum()
if B >= 1:
    st.write(f"Perkiraan signifikansi kasar di sekitar puncak: "
             f"S / sqrt(B) = {S / np.sqrt(B):.1f}")
else:
    st.write("Background hampir nol, sehingga S / sqrt(B) tidak bermakna.")

st.markdown(
    """
**Cara membaca hasil fit:**

- **mu** adalah massa Z hasil pengukuran. Bandingkan dengan 91,2 GeV.
- **sigma** adalah lebar puncak.
- **Galat sqrt(N)** berasal dari statistik Poisson untuk hitungan event.
- **chi2 tereduksi** sekitar 1 berarti model cocok dengan data. Jauh di atas 1
  berarti model kurang cocok.
- **Panel bawah** seharusnya tersebar acak di sekitar nol, sebagian besar
  antara -2 dan 2.
- Jika background = 0, nilai k tidak bermakna karena tidak ada data yang
  menentukannya.
"""
)

# ------------------------------------------------------------
# 6. Ilustrasi proses
# ------------------------------------------------------------
st.header("6. Ilustrasi Proses Peluruhan")

fig3, ax3 = plt.subplots(figsize=(8, 4.5))

# Z boson digambar sebagai garis bergelombang
x_z = np.linspace(0.6, 4.6, 300)
y_z = 3.0 + 0.18 * np.sin(2 * np.pi * (x_z - 0.6) / 0.5)
ax3.plot(x_z, y_z, color=WARNA_Z, linewidth=2.5)

# Titik peluruhan (vertex)
ax3.plot(4.6, 3.0, "o", color="black", markersize=10)

# Panah dua muon yang keluar dari vertex
ax3.annotate("", xy=(8.6, 5.0), xytext=(4.6, 3.0),
             arrowprops=dict(arrowstyle="-|>", color=WARNA_DATA,
                             linewidth=2.5, mutation_scale=22))
ax3.annotate("", xy=(8.6, 1.0), xytext=(4.6, 3.0),
             arrowprops=dict(arrowstyle="-|>", color=WARNA_BKG,
                             linewidth=2.5, mutation_scale=22))

# Label
ax3.text(2.6, 3.5, "Z boson (91.2 GeV)", ha="center", fontsize=13,
         color=WARNA_Z)
ax3.text(8.8, 5.0, r"$\mu^-$", va="center", fontsize=20)
ax3.text(8.8, 1.0, r"$\mu^+$", va="center", fontsize=20)
ax3.text(4.6, 2.2, "titik peluruhan", ha="center", fontsize=10)
ax3.text(8.6, 3.0, "terekam\ndetektor", ha="center", va="center", fontsize=11)

ax3.set_title(r"Peluruhan $Z \rightarrow \mu^+ \mu^-$")
ax3.set_xlim(0, 10)
ax3.set_ylim(0, 6)
ax3.axis("off")
fig3.tight_layout()
st.pyplot(fig3)
plt.close(fig3)

st.markdown(
    "Gelombang merah adalah Z yang umurnya super singkat. Dua panah adalah "
    "muon yang benar-benar kita lihat. Muatannya berlawanan karena Z netral. "
    "Gambar ini skema saja, sudut dan panjangnya tidak sesuai skala."
)

st.subheader("Animasi dari event di Bagian 2")
with st.spinner("Membuat animasi..."):
    gif = buat_animasi(pt1, eta1, phi1, pt2, eta2, phi2)
st.image(gif)
st.download_button("Unduh animasi (GIF)", data=gif,
                   file_name="peluruhan_z.gif", mime="image/gif")
st.markdown(
    "Arah muon dihitung dari eta dan phi di Bagian 2. Ini skema: lintasan dibuat lurus "
    "(medan magnet diabaikan), panjangnya tidak mewakili pT, waktunya sangat "
    "diperlambat, dan muon 1 dianggap mu-."
)

# ------------------------------------------------------------
# 7. Kesimpulan
# ------------------------------------------------------------
st.header("7. Kesimpulan")

st.markdown(
    f"""
1. **Z tidak dilihat langsung.** Umurnya terlalu singkat, jadi yang kita amati
   adalah dua muon hasil luruhannya.
2. **Massa invarian dihitung dari pT, eta, dan phi** kedua muon. Nilainya sama
   di semua kerangka acuan, sehingga bisa dipakai untuk mengenali induknya.
3. **Histogram membentuk puncak di sekitar 91 GeV**, menonjol di atas
   background yang menurun mulus.
4. **Fitting mengukur massa Z dari data kita sendiri:**
   {mu:.3f} +- {galat_mu:.3f} GeV, dibandingkan acuan PDG {M_Z_PDG} GeV.

"Data kita sendiri" di sini berarti data hasil simulasi. Langkah berikutnya
yang seru: pakai metode yang sama pada data dimuon asli dari ATLAS Open Data.
"""
)
