# Klasifikasi Kategori Produk di Marketplace Menggunakan GraphSAGE

Proyek mata kuliah Graf Sains Data. Produk Tokopedia dimodelkan sebagai graf: tiap produk adalah node, dan produk yang judulnya mirip atau berasal dari toko yang sama dihubungkan dengan edge. Tujuannya memprediksi kategori produk (15 kelas) dengan GraphSAGE, lalu membandingkannya dengan MLP yang memakai fitur yang persis sama. Karena fiturnya identik, selisih MLP dan GraphSAGE murni berasal dari struktur graf.

## Data

- **Sumber:** hasil pencarian Tokopedia, 15 kategori induk, dikumpulkan dengan Selenium.
- **Node:** 9.406 produk setelah dibersihkan (146 judul duplikat dibuang), dari 5.710 toko. Tiap kategori berisi 586–650 produk.
- **Label:** kategori halaman pencarian (`query_sc`), dipetakan ke kolom `label` 0–14.

Kategori: makanan-minuman, mainan-hobi, ibu-bayi, elektronik, kecantikan, olahraga, otomotif, handphone-tablet, komputer-laptop, kesehatan, dapur, rumah-tangga, fashion-wanita, fashion-pria, perawatan-hewan.

## Graf v1 (`03_graph-construction.ipynb`)

Graf homogen produk–produk yang dipakai untuk training.

- **Fitur node (770 dimensi):** embedding judul IndoBERT (`indobenchmark/indobert-base-p1`, mean pooling, 768) ‖ `log_price` ‖ `rating`. Setiap kolom di-z-score supaya dua fitur numerik tidak mendominasi dimensi embedding.
- **Edge `similar_title`:** k tetangga terdekat menurut cosine similarity embedding judul, tanpa ambang (`SIM_THRESHOLD = None`), tak berarah. Pencarian memakai FAISS bila terpasang.
- **Edge `same_shop`:** setiap produk dihubungkan ke maksimal 10 produk acak dari toko yang sama (sampling, bukan klik penuh; seed 42).
- **Split 60/20/20:**
  - `random`: stratified per kelas (5.643 / 1.881 / 1.882).
  - `shop`: shop-disjoint, toko utuh masuk ke satu bagian saja, sehingga toko di test tidak pernah muncul di train (5.644 / 1.878 / 1.884).

Varian edge untuk ablation (homofili dihitung hanya pada edge train–train di random split, supaya tidak memakai label val/test):

| Varian | Edge tak berarah | Homofili train–train | Edge train–test di shop split |
|---|---|---|---|
| `shop` | 11.990 | 90,7% | 0,0% |
| `title_k5` | 35.546 | 93,5% | 21,6% |
| `both_k5` | 43.798 | 92,9% | 16,2% |
| `title_k10` | 69.798 | 91,1% | 22,6% |
| **`both_k10`** (utama) | 76.896 | 91,1% | 19,3% |
| `title_k20` | 136.068 | 86,8% | 23,2% |
| `both_k20` | 141.963 | 87,1% | 21,3% |

Pada `both_k10` seluruh produk berada dalam satu komponen terhubung. Notebook ini juga memuat diagnostik ambang similarity, distribusi derajat, contoh lingkungan satu produk, dan visualisasi graf lengkap (force-directed layout).

## Training (`04_training-graphsage.ipynb`)

Arsitektur (sama untuk semua model, hanya jenis layer yang berbeda):

```
x (770) -> [layer -> ReLU -> dropout] x NUM_LAYERS -> Linear(hidden -> 15) -> softmax
```

- `sage`: `SAGEConv` dengan agregasi mean.
- `mlp`: `Linear`, mengabaikan edge (baseline dengan fitur yang sama).
- `gcn`, `gat`: pembanding opsional (tambahkan ke `COMPARE_MODELS`).

Pengaturan default: hidden 256, 2 layer, dropout 0,5, Adam lr 0,01, weight decay 5e-4, 200 epoch, early stopping pada macro-F1 validasi (patience 50). Training full-batch dan transduktif; dengan `INDUCTIVE = True`, edge yang menyentuh node test dibuang saat training. Metrik utama macro-F1, setiap konfigurasi dijalankan dengan 5 seed.

Isi notebook:

| Bagian | Isi |
|---|---|
| 3–6 | Run utama MLP vs GraphSAGE: kurva latih/validasi, F1 per kategori, confusion matrix, analisis error, t-SNE |
| 7a | MLP vs GraphSAGE pada random dan shop-disjoint split |
| 7b | Ablation jenis edge (toko / judul / keduanya) dan k = 5, 10, 20 |
| 7c | Jumlah layer (1, 2, 3) |
| 7d | Efisiensi label (1%, 5%, 20%, 60% produk berlabel) |
| 9 | Hyperparameter tuning: random search, uji ulang 5 seed, evaluasi akhir default vs tuning |

Hasil eksperimen disimpan per run ke `results-v1/experiments.csv` dan `results-v1/tuning.csv`. Konfigurasi yang sudah ada di file tersebut tidak dijalankan ulang, jadi notebook bisa dihentikan lalu dilanjutkan. Hapus kedua file itu jika graf atau hyperparameter diubah.

## Hasil

Macro-F1 test (%), rata-rata 5 seed, hyperparameter default.

**MLP vs GraphSAGE (`both_k10`):**

| Split | MLP | GraphSAGE | Selisih |
|---|---|---|---|
| random | 96,54 ± 0,29 | 97,08 ± 0,18 | +0,54 |
| shop-disjoint | 95,55 ± 0,35 | 96,90 ± 0,25 | +1,35 |

**Ablation jenis edge (GraphSAGE):**

| Edge | random | shop-disjoint |
|---|---|---|
| MLP (tanpa edge) | 96,54 | 95,55 |
| `shop` | 96,19 | 96,06 |
| `title_k10` | 96,90 | 96,77 |
| `both_k5` | 97,14 | 96,95 |
| `both_k10` | 97,08 | 96,90 |
| `both_k20` | 96,99 | 96,94 |

Edge judul memberi tambahan kecil di random split (+0,36 untuk k = 10). Edge toko saja justru sedikit menurunkan skor di random split (−0,35), tetapi membantu di shop-disjoint (+0,51).

**Efisiensi label (random split):**

| Produk berlabel | MLP | GraphSAGE | Selisih |
|---|---|---|---|
| 1% (91 produk) | 68,93 | 80,26 | +11,33 |
| 5% (471) | 87,75 | 92,91 | +5,16 |
| 20% (1.881) | 94,08 | 95,82 | +1,74 |
| 60% (5.643) | 96,54 | 97,08 | +0,54 |

**Jumlah layer (random split):** 1 layer memberi hasil terbaik untuk kedua model (MLP 96,99; GraphSAGE 97,20). Layer ketiga menurunkan skor.

**Hyperparameter tuning (bagian 9):**

| | Default | Hasil tuning |
|---|---|---|
| MLP | h256, 2 layer, dropout 0,5, lr 0,01, wd 5e-4 | h512, 1 layer, dropout 0,7, lr 0,01, wd 5e-4 |
| GraphSAGE | both_k10, h256, 2 layer, dropout 0,5, lr 0,01, wd 5e-4 | both_k5, h256, 1 layer, dropout 0,7, lr 0,01, wd 0 |

| Macro-F1 test | MLP default | MLP tuning | GraphSAGE default | GraphSAGE tuning |
|---|---|---|---|---|
| random | 96,54 ± 0,29 | 97,33 ± 0,09 | 96,91 ± 0,10 | 97,31 ± 0,20 |
| shop-disjoint | 95,55 ± 0,35 | 95,95 ± 0,37 | 96,77 ± 0,28 | 96,84 ± 0,24 |

Kedua model overfitting (macro-F1 train ±100%), sehingga tuning memilih kapasitas lebih kecil dan dropout lebih besar. Setelah keduanya di-tuning dengan anggaran yang sama, GraphSAGE dan MLP setara di random split (97,31 vs 97,33). Keunggulan GraphSAGE yang bertahan ada pada shop-disjoint split (+0,89) dan saat label sedikit.

Angka GraphSAGE default di tabel tuning (96,91) sedikit berbeda dari tabel pertama (97,08) karena berasal dari run terpisah dengan batas 300 epoch, dan agregasi GraphSAGE di GPU tidak sepenuhnya deterministik (selisih ±0,1–0,3 poin).

## Struktur folder

```
# Kode (dijalankan berurutan dari root repo)
crawl_tokped.py               0. crawler Tokopedia (opsional)       -> csv_v2/
01_preprocessing.ipynb        1. pembersihan + fitur node           -> processed/
02_ena.ipynb                  2. Exploratory Network Analysis       -> figures/
03_graph-construction.ipynb   3. konstruksi graf v1 + split         -> graph-v1/
04_training-graphsage.ipynb   4. training, eksperimen, tuning       -> results-v1/
requirements.txt

# Data dan hasil
csv_v2/                       data mentah hasil crawl, satu CSV per kategori
processed/
  products_clean.csv          tabel node (node_id, judul, harga, toko, label, ...)
graph-v1/
  nodes.csv                  node_idx, product_id, judul, toko, label, split_random, split_shop
  edges.csv                  edge varian utama (src, dst, type, weight)
  x.npy, y.npy               fitur node (9406 x 770) dan label
  edge_index.npz             edge_index dua arah untuk semua varian (shop, title_k*, both_k*)
  emb_indobert.npz           cache embedding judul per product_id
  layout_both_k10.npz        cache posisi visualisasi graf lengkap
  data_v1.pt                 objek PyTorch Geometric Data (varian utama + mask kedua split)
  meta.json                  konfigurasi graf, kelas, dan statistik tiap varian
results-v1/
  experiments.csv            semua run bagian 7 (satu baris per run)
  summary.csv                rata-rata ± simpangan baku per konfigurasi
  predictions_test.csv       prediksi MLP dan GraphSAGE pada test + probabilitas GraphSAGE
  tuning.csv                 semua run hyperparameter tuning
  tuning_summary.csv         default vs tuning, kedua split
  sage_main.pt, sage_tuned.pt  bobot GraphSAGE default dan hasil tuning (state_dict + config)
  *.png                      kurva latih dan grafik tuning
```

Edge di `graph-v1/edges.csv` disimpan sekali per pasangan (`src < dst`), padahal grafnya tak berarah. `graph-v1/edge_index.npz` dan `data_v1.pt` sudah dua arah dan siap dipakai PyTorch Geometric.

## Cara menjalankan

```bash
pip install -r requirements.txt
```

Jalankan berurutan dari folder root repo:

0. **`python crawl_tokped.py`** (opsional): hanya perlu kalau ingin mengambil data baru. Hasilnya sudah tersedia di `csv_v2/`. Tambahkan `--show` kalau mode headless diblokir.
1. **`01_preprocessing.ipynb`**: membaca `csv_v2/*.csv`, lalu membuat `products_clean.csv`, `title_emb.npy`, `price_feat.npy`, `x_node.npy`, `y.npy`, dan `meta.json`. File `.npy` di `processed/` tidak ikut di repo karena ukurannya besar (sekitar 29 MB per file). Proses embedding IndoBERT lebih cepat dengan GPU.
2. **`02_ena.ipynb`**: statistik graf, distribusi derajat, homophily, analisis toko, centrality, dan deteksi komunitas Louvain. Gambar disimpan ke `figures/`. Notebook ini membaca `processed/y.npy`, `processed/title_emb.npy`, `processed/edges_title_knn.csv`, dan `processed/edges_same_shop.csv`, yang tidak ikut di repo. Kedua CSV edge dibuat oleh `edge.ipynb`, yang sudah dihapus tetapi masih tersedia di riwayat git (commit `030b56a`).
3. **`03_graph-construction.ipynb`**: membaca `products_clean.csv`, menghitung ulang embedding IndoBERT (atau memakai cache `graph-v1/emb_indobert.npz`), membangun semua varian edge dan split, lalu menyimpan hasilnya ke `graph-v1/`. Notebook ini membaca `DATA_PATH = Path("products_clean.csv")` dari folder kerja, jadi ubah menjadi `Path("processed/products_clean.csv")` atau salin file tersebut ke root sebelum menjalankan. Pilihan embedding lain: `EMBED_BACKEND = "minilm"`, atau `"tfidf"` untuk uji cepat tanpa GPU. Visualisasi graf lengkap butuh ±3 menit saat pertama kali.
4. **`04_training-graphsage.ipynb`**: membaca `graph-v1/` dan menyimpan hasil ke `results-v1/`. Set `RUN_EXPERIMENTS = False` untuk menjalankan run utama saja. Seluruh eksperimen bagian 7 dan tuning bagian 9 butuh sekitar 1–1,5 jam di GPU jika `experiments.csv` dan `tuning.csv` dihapus.

Memuat graf v1 di notebook lain:

```python
import numpy as np, pandas as pd, torch
from torch_geometric.data import Data

x, y = np.load("graph-v1/x.npy"), np.load("graph-v1/y.npy")
ei = np.load("graph-v1/edge_index.npz")          # kunci: shop, title_k5, both_k5, title_k10, both_k10, ...
nodes = pd.read_csv("graph-v1/nodes.csv")

def make_data(variant, split_col="split_random"):  # atau "split_shop"
    d = Data(x=torch.from_numpy(x), edge_index=torch.from_numpy(ei[variant]), y=torch.from_numpy(y))
    for part in ("train", "val", "test"):
        d[f"{part}_mask"] = torch.from_numpy((nodes[split_col] == part).to_numpy())
    return d
```

## Catatan

- Tanpa login, Tokopedia hanya memberikan halaman pertama hasil pencarian (60 produk per kata kunci). Karena itu, crawler memakai banyak kata kunci untuk setiap kategori.
- Dari 1.503 toko yang punya lebih dari satu produk, 89,6% hanya menjual satu kategori, sehingga model bisa "menghafal toko". Karena itu evaluasi juga memakai shop-disjoint split; pada split ini edge `same_shop` tidak pernah menghubungkan train dan test.
- Fitur di `processed/` (dari `01_preprocessing.ipynb`, 769 dimensi: embedding + harga) berbeda dari fitur graf v1 (770 dimensi: embedding + log harga + rating). Training memakai fitur graf v1.
- Hasil bagian 7 (ablation dan efisiensi label) masih memakai hyperparameter default, belum konfigurasi hasil tuning.
- Data dikumpulkan hanya untuk keperluan tugas kuliah.
