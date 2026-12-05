# Implementasi Relational Graph Convolutional Network (R-GCN) untuk Prediksi Relasi pada Knowledge Graph Materi Pembelajaran

**Mata Kuliah:** Graf Sains Data  
**Program Studi:** S1 Sains Data, Fakultas Matematika dan Ilmu Pengetahuan Alam, Universitas Negeri Surabaya  
**Kelas:** 2023-A  
**Sumber Dataset:** K12-KGraph (Hugging Face)

---

## 👥 Tim Peneliti

| Peran | Nama | NIM |
| :--- | :--- | :--- |
| **Ketua** | Mochammad Edo Pramudya | 23031554070 |
| **Anggota 1** | Ahmad Marannuang Tajibu | 23031554040 |
| **Anggota 2** | Muhammad Aqsa Firdaus | 23031554087 |
| **Anggota 3** | Sheila Edistya Salsabilla | 23031554056 |
| **Anggota 4** | Salwa Nadhifah Az Zahrah | 23031554136 |

---

## 📌 Deskripsi Proyek

**Permasalahan Graf:** *Link Prediction* (*Transductive Learning*)

*Knowledge Graph* merupakan representasi pengetahuan yang terdiri atas entitas dan hubungan antarentitas, yang dalam bidang pendidikan dapat menggambarkan keterkaitan antara konsep, keterampilan, latihan, bab, dan materi pembelajaran. Namun, suatu *knowledge graph* dapat memiliki hubungan yang belum tercatat atau belum lengkap sehingga membatasi kemampuan sistem dalam memahami keterkaitan antarmateri pembelajaran.

Proyek ini menerapkan **Relational Graph Convolutional Network (R-GCN)** untuk mempelajari pola hubungan antarentitas berdasarkan struktur graf dan berbagai jenis relasinya, guna memprediksi hubungan antarentitas yang disembunyikan dari data pelatihan. Karena atribut simpul pada dataset hanya memuat identitas, jenis entitas, dan nama materi tanpa atribut jenjang pendidikan secara eksplisit, penelitian ini berfokus penuh pada pemodelan struktur topologi dan prediksi relasi antarentitas.

### Pertanyaan Penelitian
> Bagaimana kemampuan model Relational Graph Convolutional Network (R-GCN) dalam memprediksi hubungan antarentitas pada Knowledge Graph materi pembelajaran?

### Tujuan Penelitian (*Objectives*)
1. Memahami struktur dan karakteristik *Knowledge Graph* materi pembelajaran.
2. Melakukan *preprocessing* terhadap data *node* dan *edge*.
3. Membangun model R-GCN untuk mempelajari representasi *node* dan relasi.
4. Melatih model untuk memprediksi hubungan antarentitas.
5. Mengevaluasi hasil prediksi menggunakan metrik yang sesuai untuk *link prediction*.

---

## 📊 Dataset & Hasil Eksplorasi (`code.ipynb`)

Dataset bersumber dari **K12-KGraph** (Hugging Face) dan terdiri atas dua berkas utama, yaitu `nodes.json` dan `edges.json`.

### 1. Skema Fitur Dataset
* **`nodes.json` (3 Atribut):**
  * `id` (*String*): Identitas unik setiap simpul (contoh: `biology_7a_rjb_cpt1`).
  * `label` (*String*): Kategori atau jenis simpul (contoh: `Concept`, `Skill`, `Exercise`).
  * `name` (*String*): Nama atau keterangan entitas pembelajaran.
* **`edges.json` (3 Atribut):**
  * `source` (*String*): ID simpul asal yang membentuk hubungan.
  * `target` (*String*): ID simpul tujuan yang terhubung dengan simpul asal.
  * `type` (*String*): Jenis hubungan antara simpul asal dan simpul tujuan.

### 2. Ringkasan Statistik & Audit Kualitas Data
* **Jumlah Seluruh Simpul (*Nodes*):** $10.685$
* **Jumlah Seluruh Busur (*Edges*):** $23.278$
* **Jumlah Jenis Simpul (*Unique*):** $7$
* **Jumlah Jenis Relasi (*Unique*):** $9$
* **Density & Sparsity:** Dengan asumsi graf berarah tanpa *self-loop*, nilai *density* adalah $0,00020391$ dan tingkat *sparsity* mencapai $99,98\%$, sehingga tergolong sebagai *sparse graph*.
* **Pemeriksaan Kualitas Data:**
  * *Missing value* pada atribut simpul dan busur: `0`
  * ID simpul duplikat: `0`
  * Baris busur duplikat secara keseluruhan: `0`
  * Busur dengan ID simpul tidak ditemukan: `0`

### 3. Distribusi Jenis Simpul (*Node Imbalance*)
Distribusi jenis simpul memiliki rasio ketidakseimbangan antara simpul terbanyak (`Concept`) dan paling sedikit (`Book`) sebesar $\frac{6574}{48} \approx 136,96 : 1$.

| Jenis Simpul (`label`) | Deskripsi | Jumlah | Persentase |
| :--- | :--- | ---: | ---: |
| `Concept` | Konsep atau materi pembelajaran | 6.574 | 61,53% |
| `Skill` | Keterampilan yang perlu dikuasai siswa | 1.364 | 12,77% |
| `Exercise` | Latihan atau soal pembelajaran | 1.174 | 10,99% |
| `Experiment` | Kegiatan atau eksperimen pembelajaran | 652 | 6,10% |
| `Section` | Bagian atau subbagian materi dalam buku | 609 | 5,70% |
| `Chapter` | Bab dalam buku pembelajaran | 264 | 2,47% |
| `Book` | Buku yang menjadi sumber materi pembelajaran | 48 | 0,45% |
| **Total** | | **10.685** | **100,00%** |

### 4. Distribusi Jenis Relasi (*Relation Imbalance*)
Distribusi jenis relasi memiliki rasio ketidakseimbangan antara relasi terbanyak (`appears_in`) dan paling sedikit (`leads_to`) sebesar $\frac{10771}{594} \approx 18,13 : 1$.

| Jenis Relasi (`type`) | Deskripsi | Jumlah | Persentase |
| :--- | :--- | ---: | ---: |
| `appears_in` | Entitas muncul dalam bagian materi tertentu | 10.771 | 46,27% |
| `prerequisites_for` | Suatu materi menjadi prasyarat bagi materi lain | 3.703 | 15,91% |
| `relates_to` | Keterkaitan antara dua entitas | 2.174 | 9,34% |
| `is_a` | Hubungan kategori atau jenis suatu konsep | 1.895 | 8,14% |
| `tests_concept` | Latihan menguji pemahaman konsep | 1.676 | 7,20% |
| `verifies` | Eksperimen memverifikasi konsep tertentu | 889 | 3,82% |
| `is_part_of` | Entitas merupakan bagian dari entitas lain | 873 | 3,75% |
| `tests_skill` | Latihan menguji keterampilan | 703 | 3,02% |
| `leads_to` | Hubungan yang mengarah pada entitas lain | 594 | 2,55% |
| **Total** | | **23.278** | **100,00%** |

### 5. Topologi & Keragaman Relasi Simpul
* **Pola Topologi Ontologi (36 Pola Unik):** Pola hubungan terbanyak adalah `Concept` $\xrightarrow{\text{appears\_in}}$ `Section` ($6.962$ busur / $29,91\%$), diikuti `Concept` $\xrightarrow{\text{prerequisites\_for}}$ `Concept` ($2.518$ busur / $10,82\%$), `Concept` $\xrightarrow{\text{relates\_to}}$ `Concept` ($2.142$ busur / $9,20\%$), `Concept` $\xrightarrow{\text{is\_a}}$ `Concept` ($1.871$ busur / $8,04\%$), dan `Exercise` $\xrightarrow{\text{tests\_concept}}$ `Concept` ($1.676$ busur / $7,20\%$).
* **Dominasi Multi-Relasi:** Tidak ada simpul yang terisolasi; sebanyak **91,96%** ($9.826$ simpul) terhubung oleh **2 hingga 6 jenis relasi berbeda** sekaligus (terbanyak memiliki 2 jenis relasi sebesar $49,73\%$ dan 3 jenis relasi sebesar $29,12\%$), sedangkan hanya $8,04\%$ ($859$ simpul) yang memiliki 1 jenis relasi tunggal.

---

## 📁 Struktur Repositori & Cara Menjalankan

```text
├── code.ipynb      # Notebook lengkap: EDA, audit kualitas graf, visualisasi, pemodelan 2-Layer R-GCN + DistMult, dan evaluasi
├── nodes.json      # Data entitas/simpul dataset (letakkan di direktori yang sama dengan code.ipynb)
├── edges.json      # Data relasi/busur dataset (letakkan di direktori yang sama dengan code.ipynb)
└── README.md       # Dokumentasi proyek
```

### Kebutuhan Library (`venv`)
Pastikan berkas `nodes.json` dan `edges.json` berada pada direktori yang sama dengan `code.ipynb`, lalu instal pustaka yang diperlukan pada *virtual environment*:

```bash
pip install numpy pandas matplotlib torch ipykernel
```

---

## 📚 Referensi Penelitian

1. **Relational graph convolutional networks: a closer look** — <https://doi.org/10.7717/peerj-cs.1073>
2. **SRGCN: Graph-based multi-hop reasoning on knowledge graphs** — <https://doi.org/10.1016/j.neucom.2021.05.016>
3. **Relation-aware Graph Convolutional Networks for Multi-relational Network Alignment** — <https://doi.org/10.1145/3579827>
4. **Granular concept-enhanced relational graph convolution networks for link prediction in knowledge graph** — <https://doi.org/10.1016/j.ins.2024.121698>
