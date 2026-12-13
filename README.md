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

## Ölçülen metrikler (doldurulacak)

| Modül | Metrik | Sonuç |
|---|---|---|
| SAR Göz | mAP50 (swimmer) | — |
| SAR Göz | mAP50 (tüm sınıflar), FPS | — |
| Teknik Asistan | Kaynak bulma (hit@3) | — |
| Bakım Tahmini | Kompresör yıpranma MAE / R² | — |
| Bakım Tahmini | Türbin yıpranma MAE / R² | — |
