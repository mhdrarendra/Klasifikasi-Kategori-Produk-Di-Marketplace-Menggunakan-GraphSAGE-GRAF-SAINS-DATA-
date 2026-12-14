# Klasifikasi Kategori Produk di Marketplace Menggunakan GraphSAGE

Proyek mata kuliah Graf Sains Data. Produk Tokopedia dimodelkan sebagai graf: tiap produk adalah node, dan produk yang mirip atau berasal dari toko yang sama dihubungkan dengan edge. Tujuannya memprediksi kategori produk (15 kelas) dengan GraphSAGE.

## Data

- **Sumber:** hasil pencarian Tokopedia, 15 kategori induk, dikumpulkan dengan Selenium.
- **Node:** 9.406 produk setelah dibersihkan (146 judul duplikat dibuang).
- **Fitur node (769 dimensi):** embedding judul IndoBERT (`indobenchmark/indobert-base-p1`, mean pooling, 768 dimensi) ditambah harga (`log1p` lalu z-score).
- **Label:** kategori halaman pencarian (`query_sc`).

| Jenis edge | Aturan | Jumlah edge (tak berarah) | Edge homophily |
|---|---|---|---|
| `title_knn` | 10 tetangga terdekat menurut cosine similarity embedding judul | 69.798 | 0,908 |
| `same_shop` | Produk dari toko yang sama, maksimal 10 tetangga per produk (seed 42) | 11.990 | 0,900 |

Kategori: makanan-minuman, mainan-hobi, ibu-bayi, elektronik, kecantikan, olahraga, otomotif, handphone-tablet, komputer-laptop, kesehatan, dapur, rumah-tangga, fashion-wanita, fashion-pria, perawatan-hewan.

## Struktur folder

```
crawl_tokped.py      1. crawler Tokopedia            -> csv_v2/
proses.ipynb         2. pembersihan + fitur node     -> processed/
edge.ipynb           3. pembentukan edge             -> processed/edges_*.csv
ena.ipynb            4. Exploratory Network Analysis -> figures/, processed/
csv_v2/              data mentah hasil crawl, satu CSV per kategori
processed/
  products_clean.csv   tabel node (node_id, judul, harga, toko, label, ...)
  edges_title_knn.csv  src, dst, weight (cosine similarity)
  edges_same_shop.csv  src, dst
```

Semua edge disimpan sekali per pasangan (`src < dst`), padahal grafnya tak berarah. Untuk PyTorch Geometric, ubah dulu ke dua arah dengan `to_undirected`.

## Cara menjalankan

```bash
pip install -r requirements.txt
```

Jalankan berurutan dari folder root repo:

1. **`python crawl_tokped.py`** (opsional): hanya perlu kalau ingin mengambil data baru. Hasilnya sudah tersedia di `csv_v2/`. Tambahkan `--show` kalau mode headless diblokir.
2. **`proses.ipynb`**: membaca `csv_v2/*.csv`, lalu membuat `products_clean.csv`, `title_emb.npy`, `price_feat.npy`, `x_node.npy`, `y.npy`, dan `meta.json`. File `.npy` tidak ikut di repo karena ukurannya besar (sekitar 29 MB per file), jadi **notebook ini wajib dijalankan dulu**. Proses embedding IndoBERT lebih cepat dengan GPU.
3. **`edge.ipynb`**: membuat `edges_title_knn.csv` dan `edges_same_shop.csv`. Kedua file ini sudah ada di repo.
4. **`ena.ipynb`**: statistik graf, distribusi derajat, homophily, analisis toko, centrality, dan deteksi komunitas Louvain. Gambar disimpan ke `figures/`.

## Catatan

- Tanpa login, Tokopedia hanya memberikan halaman pertama hasil pencarian (60 produk per kata kunci). Karena itu, crawler memakai banyak kata kunci untuk setiap kategori.
- Dari 1.503 toko yang punya lebih dari satu produk, 89,6% hanya menjual satu kategori, sehingga model bisa "menghafal toko". Pembagian train/test sebaiknya berbasis toko (lihat bagian 4 di `ena.ipynb`).
- Data dikumpulkan hanya untuk keperluan tugas kuliah.
