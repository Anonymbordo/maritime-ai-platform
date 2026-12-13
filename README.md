# Maritime AI Platform (Akıllı Filo Platformu)

Deniz platformları için üç modüllü, **on-prem çalışacak şekilde tasarlanmış** yapay zeka platformu.

| Modül | Klasör | Ne yapar |
|---|---|---|
| SAR Göz | `sar_goz/` | Drone/kamera görüntüsünde suda insan, bot ve can kurtarma ekipmanı tespiti + takip (küçük nesne için SAHI tiled çıkarım) |
| Teknik Asistan | `teknik_asistan/` | Teknik kılavuzlar üzerinde hibrit RAG (BM25 + çok dilli embedding), yerel LLM (Ollama), kaynak gösteren cevaplar |
| Bakım Tahmini | `bakim_tahmini/` | Gaz türbini sensör verisinden kompresör/türbin yıpranma tahmini, bakım uyarısı, anomali tespiti |
| Panel | `panel/` | Üç modülü tek operatör ekranında birleştiren Streamlit arayüzü |

> **Not:** `teknik_asistan/docs/` altındaki kılavuzlar **tamamen kurgusaldır** ("ÖRNEK-18 SAR Botu"). Gerçek bir firmaya ait değildir. Gerçek kurulumda firmanın kendi dokümanları aynı klasöre konur.

## Kurulum

Windows / PowerShell (NVIDIA, CUDA 12.4 PyTorch):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
$env:HF_HOME = "$PWD\data\huggingface"
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
python -m bakim_tahmini.train --synthetic
```

Aktivasyon engellenirse komutlarda `python` yerine `.\.venv\Scripts\python.exe` kullanın.
Sentetik eğitim yalnızca kurulum testidir; ardından gerçek UCI verisiyle yeniden eğitin.

Linux / macOS:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

İsteğe bağlı (yerel LLM için): [Ollama](https://ollama.com) kur, ardından `ollama pull qwen2.5:7b-instruct`.

## Hızlı başlangıç

```bash
# 1) Bakım Tahmini — veriyi indir (UCI), eğit, değerlendir
python -m bakim_tahmini.train --data data/naval/data.txt

# 2) Teknik Asistan — indeksle ve soru sor
python -m teknik_asistan.ingest
python -m teknik_asistan.ask "Motor yağ basıncı alarmı E-104 ne demek?"
python -m teknik_asistan.evaluate          # kaynak bulma başarımı
uvicorn teknik_asistan.api:app --port 8001 # REST API

# 3) SAR Göz — SeaDronesSee'yi YOLO formatına çevir, eğit, videoda çalıştır
python -m sar_goz.convert_coco --coco-root data/seadronessee --out data/sds_yolo
python -m sar_goz.train --data data/sds_yolo/data.yaml --epochs 50
python -m sar_goz.infer --weights runs/sar/weights/best.pt --source video.mp4 --sahi

# 4) Panel
streamlit run panel/app.py
```

## Veri setleri

- **SeaDronesSee (Object Detection v2)** — açık denizde drone görüntüleri; yüzücü, bot, jetski, can kurtarma ekipmanı, şamandıra. Resmi siteden COCO formatında indir, `data/seadronessee/{images,annotations}` altına koy.
- **UCI Condition Based Maintenance of Naval Propulsion Plants** — fırkateyn tipi gemi gaz türbini simülasyon verisi (11.934 satır, 16 sensör, 2 yıpranma katsayısı). `data.txt` dosyasını `data/naval/` altına koy.

SAR eğitimi için [Colab defteri](notebooks/sar_train_colab.ipynb) L4/A100 üzerinde
YOLO11s, `imgsz=1280`, `batch=16`, `epochs=50` kullanır. SeaDronesSee verisini
kendiniz Drive'a `MyDrive/seadronessee/images/{train,val}` ve
`MyDrive/seadronessee/annotations/instances_{train,val}.json` olarak koyun.
Defter `--copy` ile dönüşüm yapar; `runs` çıktılarını tarihli bir Drive klasörüne
kaydeder, sınıf bazlı mAP50 ve örnek SAHI çıkarımını gösterir.

## Ölçülen metrikler

| Modül | Metrik | Sonuç |
|---|---|---|
| SAR Göz | mAP50 (swimmer) | — |
| SAR Göz | mAP50 (tüm sınıflar), FPS | — |
| Teknik Asistan | Kaynak bulma hit@1 / hit@3 / MRR (embedding + BM25, 15 soru) | 0.8666666666666667 / 0.9333333333333333 / 0.888888888888889 |
| Teknik Asistan | Kaynak bulma hit@1 / hit@3 / MRR (yalnız BM25, 15 soru) | 0.8 / 0.9333333333333333 / 0.8555555555555556 |
| Bakım Tahmini — Rastgele test | Kompresör MAE / R² / durum doğruluğu | 0.0005624643809500872 / 0.9970314591010694 / 0.9752827817343946 |
| Bakım Tahmini — Rastgele test | Türbin MAE / R² / durum doğruluğu | 0.00038148556958687624 / 0.9943087923310582 / 0.9589442815249267 |
| Bakım Tahmini — Görülmemiş yıpranma | Kompresör MAE / R² / durum doğruluğu | 0.0005375633204533223 / 0.9972541476284982 / 0.9867521367521368 |
| Bakım Tahmini — Görülmemiş yıpranma | Türbin MAE / R² / durum doğruluğu | 0.0003559854280600306 / 0.9948559487250336 / 0.9611111111111111 |

Bakım ölçümleri: 13 Aralık 2026, gerçek UCI verisi (11.934 satır, 14 değişken sensör),
`python -m bakim_tahmini.train --data data/naval/data.txt` çıktısı.
Durum doğruluğu 0–1 aralığındadır. Rastgele test %20 ve `random_state=42` kullanır.
Görülmemiş yıpranma testi, sıralı kompresör katsayılarının `levels[1::5]`
seviyelerini eğitimden tamamen çıkarır; ayrı bir gerçek gemi testi değildir.
Yerel rapor: `bakim_tahmini/artifacts/report.json` (Git dışında).

Kurulum doğrulaması: Python 3.12.10, PyTorch 2.6.0+cu124, torchvision 0.21.0+cu124,
CUDA 12.4, NVIDIA GeForce RTX 4050 Laptop GPU; `torch.cuda.is_available()` → `True`.
Sentetik eğitim de başarıyla tamamlandı; tabloda yalnızca gerçek UCI sonuçları var.

Teknik Asistan ölçümü: `intfloat/multilingual-e5-small` ile 22 parça indekslendi;
`python -m teknik_asistan.evaluate` ve karşılaştırma için `--no-emb` çalıştırıldı.
**“Denize adam düştü prosedürü nedir?” sorusu her iki modda da doğru İngilizce
bölümü ilk 10 sonuçta bulamadı (`rank=None`).** İngilizce “How do I recover a
person who fell overboard?” sorusu `Man overboard (MOB) procedure` bölümünü 1.
sırada buldu. Embedding kurulumu başarılı olsa da bu Türkçe/İngilizce örnekte
kaynak bulma sorunu sürüyor. MRR, değerlendiricinin ilk 10 sonucu üzerinden hesaplanır.

Model önbelleği `data/huggingface` altındadır. Yeni PowerShell oturumlarında da
`$env:HF_HOME = "$PWD\data\huggingface"` ayarlayın; model indirildikten sonra
çevrimdışı kullanım için `$env:HF_HUB_OFFLINE = "1"` ekleyebilirsiniz.

Ollama `qwen2.5:7b-instruct` indirildi ve
`python -m teknik_asistan.ask "Motor yağ basıncı alarmı E-104 ne demek?"`
ile test edildi. LLM cevabı `[1]` kaynak numarasını, `ORN-OF-1180` yağ filtresini
ve `ORN-PS-0450` basınç sensörünü doğru içerdi; 1,5 / 3,0 bar eşikleri ile
düşük yağ basıncıyla seyir yapılmaması uyarısı da yer aldı.

Panel, Streamlit AppTest ile gerçek UCI modeli üzerinde doğrulandı: bakım
metrikleri ve grafikler, boş veri yolunda sentetik veri, Teknik Asistan'ın
kaynaklı ve Ollama cevapları, SAR ağırlığı yokken uyarı. HTTP sağlık kontrolü
`200 ok` döndü. SAR eğitimi ve gerçek görüntü çıkarımı yerelde yapılmadı;
tablodaki SAR alanları bu nedenle boş bırakıldı.
