"""
Crawler produk Tokopedia per kategori dengan Selenium.

Cara kerja: Chrome membuka halaman pencarian `tokopedia.com/search?q=<kata kunci>&sc=<id kategori>`,
lalu respons GraphQL `SearchProductV5Query` yang dimuat halaman itu dibaca dari log jaringan Chrome.
Filter `sc` membatasi hasil ke satu kategori induk, jadi label = `query_sc`.
Setiap produk dicek lagi: `category.id` dari API harus sama dengan `sc`.

Tanpa login, Tokopedia hanya memberi halaman pertama hasil pencarian (60 produk);
halaman 2 dan "Muat Lebih Banyak" membalas totalData 0. Karena itu dipakai banyak kata kunci
per kategori, masing-masing satu halaman.

Jalankan dari folder data-produk-tokopedia:
    python crawl_selenium.py              # semua kategori (yang sudah selesai dilewati)
    python crawl_selenium.py 63 61        # kategori tertentu saja (ditimpa ulang)
    python crawl_selenium.py --show       # tampilkan jendela Chrome (kalau headless diblokir)
    python crawl_selenium.py --rebuild    # buat ulang csv_v2/ dan json_v2/ dari raw_v2/ tanpa crawl
"""
import json, os, random, re, sys, time
import pandas as pd
from selenium import webdriver
from selenium.common.exceptions import TimeoutException, WebDriverException

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "csv_v2")
JSON_DIR = os.path.join(HERE, "json_v2")
RAW_DIR = os.path.join(HERE, "raw_v2")
TARGET = 600
DELAY = (4, 8)

CATEGORIES = {
    35:   ("makanan-minuman",  ["kopi", "snack", "sambal", "teh", "kue kering", "madu", "keripik", "mie instan",
                                "coklat", "minuman serbuk", "bumbu dapur", "frozen food", "kacang", "sirup"]),
    55:   ("mainan-hobi",      ["mainan anak", "lego", "puzzle", "action figure", "mobil remote", "diecast",
                                "boneka", "gundam", "rubik", "slime", "kartu koleksi", "mainan edukasi", "drone", "model kit"]),
    56:   ("ibu-bayi",         ["popok bayi", "baju bayi", "susu formula", "botol susu", "stroller", "perlengkapan bayi",
                                "gendongan bayi", "tisu basah", "mpasi", "pompa asi", "kasur bayi", "sabun bayi", "baju hamil", "empeng"]),
    60:   ("elektronik",       ["kipas angin", "lampu led", "rice cooker", "speaker", "setrika", "stop kontak",
                                "blender", "televisi", "cctv", "dispenser", "vacuum cleaner", "headphone", "baterai", "ac"]),
    61:   ("kecantikan",       ["serum wajah", "lipstik", "sunscreen", "facial wash", "parfum", "bedak",
                                "toner", "masker wajah", "shampoo", "maskara", "foundation", "body lotion", "cushion", "eyeliner"]),
    62:   ("olahraga",         ["sepatu lari", "raket badminton", "dumbbell", "jersey", "matras yoga", "bola",
                                "sepeda", "alat pancing", "tenda camping", "sarung tinju", "skipping", "shuttlecock", "kacamata renang", "tas gym"]),
    63:   ("otomotif",         ["aksesoris motor", "aksesoris mobil", "helm", "oli", "spion", "lampu motor",
                                "ban motor", "jas hujan", "cover mobil", "kampas rem", "busi", "parfum mobil", "knalpot", "aki"]),
    65:   ("handphone-tablet", ["case hp", "charger", "tablet", "tempered glass", "kabel data", "powerbank",
                                "handphone", "holder hp", "tongsis", "earphone", "smartwatch", "ipad", "samsung", "iphone"]),
    297:  ("komputer-laptop",  ["laptop", "mouse", "keyboard", "ssd", "monitor", "flashdisk",
                                "printer", "ram", "webcam", "mousepad", "harddisk", "router", "tinta printer", "cooling pad"]),
    715:  ("kesehatan",        ["vitamin", "masker", "obat", "termometer", "minyak kayu putih", "alat kesehatan",
                                "tensimeter", "suplemen", "plester", "madu herbal", "kursi roda", "obat batuk", "nebulizer", "tes kehamilan"]),
    983:  ("dapur",            ["panci", "wajan", "pisau dapur", "spatula", "rak piring", "toples",
                                "talenan", "teflon", "gelas", "piring", "sendok", "kotak makan", "saringan", "rak bumbu"]),
    984:  ("rumah-tangga",     ["sapu", "gantungan baju", "rak serbaguna", "keset", "tempat sampah", "sprei",
                                "gorden", "jam dinding", "pel lantai", "bantal", "lemari plastik", "hanger", "keranjang baju", "pengharum ruangan"]),
    1758: ("fashion-wanita",   ["dress", "hijab", "rok", "blouse", "tas wanita", "celana wanita",
                                "gamis", "cardigan", "sepatu wanita", "piyama wanita", "kulot", "sandal wanita", "jilbab", "outer wanita"]),
    1759: ("fashion-pria",     ["kemeja pria", "kaos pria", "celana pria", "jaket pria", "sepatu pria", "dompet pria",
                                "celana jeans pria", "kaos polo", "sandal pria", "hoodie pria", "ikat pinggang", "topi", "koko pria", "jam tangan pria"]),
    4030: ("perawatan-hewan",  ["makanan kucing", "pasir kucing", "kandang", "makanan anjing", "aquarium", "pakan burung",
                                "pakan ikan", "vitamin kucing", "kalung kucing", "shampoo kucing", "mainan kucing", "tempat makan kucing", "filter aquarium", "obat kucing"]),
}

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/158.0.0.0 Safari/537.36")


def make_driver(headless=True):
    o = webdriver.ChromeOptions()
    if headless:
        o.add_argument("--headless=new")
    o.add_argument("--window-size=1400,1000")
    o.add_argument(f"user-agent={UA}")
    o.add_argument("--disable-blink-features=AutomationControlled")
    o.page_load_strategy = "eager"          # jangan tunggu semua gambar/iklan selesai
    o.set_capability("goog:loggingPrefs", {"performance": "ALL"})
    d = webdriver.Chrome(options=o)
    d.set_page_load_timeout(40)
    return d


def products_of(body):
    out = []
    for x in (body if isinstance(body, list) else [body]):
        try:
            out += x["data"]["searchProductV5"]["data"]["products"] or []
        except (KeyError, TypeError):
            pass
    return out


def grab_search_responses(d, timeout=25):
    """Baca body SearchProductV5Query dari log jaringan sampai ada produk atau timeout."""
    bodies, pending, t0 = [], {}, time.time()
    while time.time() - t0 < timeout:
        for e in d.get_log("performance"):
            m = json.loads(e["message"])["message"]
            if m["method"] == "Network.responseReceived" and \
                    m["params"]["response"]["url"].endswith("/SearchProductV5Query"):
                pending[m["params"]["requestId"]] = False
            elif m["method"] == "Network.loadingFinished" and m["params"]["requestId"] in pending:
                pending[m["params"]["requestId"]] = True
        for rid, done in list(pending.items()):
            if done:
                try:
                    bodies.append(json.loads(d.execute_cdp_cmd(
                        "Network.getResponseBody", {"requestId": rid})["body"]))
                except Exception:
                    pass
                del pending[rid]
        if any(products_of(b) for b in bodies) and not pending:
            break
        time.sleep(0.8)
    return bodies


def parse_sold(text):
    """'1rb+ terjual' -> 1000, '250+ terjual' -> 250"""
    m = re.search(r"([\d.,]+)\s*(rb|jt)?", (text or "").lower())
    if not m:
        return None
    n = float(m.group(1).replace(".", "").replace(",", "."))
    return int(n * {"rb": 1_000, "jt": 1_000_000}.get(m.group(2), 1))


def parse_product(p, sc, keyword):
    price, shop = p.get("price") or {}, p.get("shop") or {}
    cat, badge = p.get("category") or {}, p.get("badge") or {}
    labels = p.get("labelGroups") or []
    sold = next((l["title"] for l in labels if l.get("position") == "ri_product_credibility"), None)
    try:
        rating = float(p.get("rating")) if p.get("rating") else None   # "" = belum ada rating
    except ValueError:
        rating = None
    # discountPercentage dari API selalu 0, jadi dihitung dari harga coret
    orig = int(re.sub(r"[^\d]", "", price.get("original") or "") or 0)
    now = price.get("number") or 0
    disc = round((orig - now) / orig * 100) if orig > now > 0 else 0
    return {
        "id": int(p["id"]),
        "name": p.get("name"),
        "price": price.get("text"),
        "price_int": price.get("number"),
        "original_price": price.get("original") or "",
        "discount_pct": disc,
        "rating": rating,
        "sold_label": sold,
        "sold_int": parse_sold(sold),
        "category_id": int(cat["id"]) if str(cat.get("id", "")).isdigit() else None,
        "category_name": cat.get("name"),
        "category_breadcrumb": cat.get("breadcrumb"),
        "query_sc": sc,
        "keyword": keyword,
        "is_ad": bool((p.get("ads") or {}).get("id")),
        "url": (p.get("url") or "").split("?")[0],
        "image_url": (p.get("mediaURL") or {}).get("image"),
        "shop_id": int(shop["id"]) if str(shop.get("id", "")).isdigit() else None,
        "shop_name": shop.get("name"),
        "shop_location": shop.get("city"),
        "shop_tier": shop.get("tier"),
        "shop_badge_url": badge.get("url"),
        "parent_id": (p.get("meta") or {}).get("parentID"),
    }


def crawl_category(d, sc, slug, keywords):
    items, raw = {}, {}
    os.makedirs(RAW_DIR, exist_ok=True)
    empty_streak = 0
    for kw in keywords:
        if len(items) >= TARGET:
            break
        d.get_log("performance")                   # buang log kata kunci sebelumnya
        try:
            d.get(f"https://www.tokopedia.com/search?st=product&q={kw.replace(' ', '+')}&sc={sc}")
        except TimeoutException:
            pass                                    # respons GraphQL biasanya sudah masuk
        bodies = grab_search_responses(d)
        raw[kw] = bodies                            # respons mentah, satu file per kategori
        json.dump(raw, open(f"{RAW_DIR}/{sc}_{slug}.json", "w", encoding="utf-8"), ensure_ascii=False)
        n = new = wrong = 0
        for p in (x for b in bodies for x in products_of(b)):
            n += 1
            row = parse_product(p, sc, kw)
            if row["category_id"] != sc:            # pastikan memang kategori ini
                wrong += 1
            elif row["id"] not in items:
                items[row["id"]] = row
                new += 1
        print(f"  [{slug}] '{kw}': {n} produk, {new} baru, {wrong} beda kategori, total {len(items)}", flush=True)
        empty_streak = empty_streak + 1 if n == 0 else 0
        if empty_streak >= 3:
            raise RuntimeError("3 kata kunci berturut-turut kosong: kemungkinan diblokir/captcha. "
                               "Tunggu beberapa menit lalu jalankan ulang (atau pakai --show).")
        time.sleep(random.uniform(*DELAY))
    return items


def save(df, sc, slug):
    """Simpan produk satu kategori ke csv_v2/ dan json_v2/ (daftar produk datar, format sama dengan json/ lama)."""
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(JSON_DIR, exist_ok=True)
    if "sold_int" in df:
        df["sold_int"] = df["sold_int"].astype("Int64")
    df.to_csv(f"{OUT_DIR}/{sc}_{slug}.csv", index=False, encoding="utf-8-sig")
    recs = json.loads(df.to_json(orient="records", force_ascii=False))
    json.dump(recs, open(f"{JSON_DIR}/{sc}_{slug}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)


def rebuild_from_raw():
    """Parse ulang raw_v2/ menjadi csv_v2/ dan json_v2/ tanpa crawl ulang."""
    for sc, (slug, kws) in CATEGORIES.items():
        f = f"{RAW_DIR}/{sc}_{slug}.json"
        if not os.path.exists(f):
            continue
        items = {}
        for kw, bodies in json.load(open(f, encoding="utf-8")).items():
            for p in (x for b in bodies for x in products_of(b)):
                row = parse_product(p, sc, kw)
                if row["category_id"] == sc and row["id"] not in items:
                    items[row["id"]] = row
        save(pd.DataFrame(items.values()), sc, slug)
        print(f"{sc}_{slug}: {len(items)} produk", flush=True)


def main():
    if "--rebuild" in sys.argv:
        return rebuild_from_raw()
    only = {int(a) for a in sys.argv[1:] if not a.startswith("--")}
    os.makedirs(OUT_DIR, exist_ok=True)
    d = make_driver(headless="--show" not in sys.argv)
    try:
        for sc, (slug, kws) in CATEGORIES.items():
            if only and sc not in only:
                continue
            path = f"{OUT_DIR}/{sc}_{slug}.csv"
            if os.path.exists(path) and not only:
                print(f"lewati {slug} (sudah ada)", flush=True)
                continue
            print(f"== {sc} {slug}", flush=True)
            df = pd.DataFrame(crawl_category(d, sc, slug, kws).values())
            save(df, sc, slug)
            if len(df):
                print(f"   simpan {len(df)} produk -> {path} | rating terisi {df.rating.notna().mean():.0%}"
                      f" | sold terisi {df.sold_int.notna().mean():.0%} | iklan {df.is_ad.sum()}", flush=True)
            time.sleep(random.uniform(10, 20))
    except WebDriverException as e:
        print("Chrome error:", e.msg if hasattr(e, "msg") else e, flush=True)
    finally:
        d.quit()


if __name__ == "__main__":
    main()
