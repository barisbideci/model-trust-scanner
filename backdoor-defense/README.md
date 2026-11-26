# backdoor-defense — Embedding yüz tanıma backdoor'ları için tespit & hafifletme

Computer Security dönem projesi, **Bölüm 2 (veri zehirleme) savunma yarısı**. Bir yüz
tanıma modelinin, girdide bir tetikleyici varken embedding'i nötr hedef kimlik
`person_X`'in galeri centroid'ine çökertecek şekilde backdoor'lanıp backdoor'lanmadığını
denetler. **Omurga-farkında:** checkpoint'ten otomatik olarak FaceNet (InceptionResnetV1,
160 px) veya CLIP ViT-B/32 (224 px) ayırt edilir — ikisi de 512-b embedding üretir, araç
ikisini de değişmeden denetler. Kanonik saldırı artık CLIP omurgasında.

Sadece savunma kodu. Laboratuvar ortamı, açık veri (LFW), nötr hedef. Hiçbir çıktı
erişim kararı ya da AUTHORIZED/UNAUTHORIZED etiketi üretmez, yalnızca *şüpheli / temiz*
bayrağı ve teşhis üretir. Saldırı kodundan bağımsızdır, yalnızca
`embedding-backdoor/INTERFACE.md`'deki dosya formatlarına güvenir.

## Kurulum

Saldırı laboratuvarıyla aynı ortamı kullanır (Python 3.12 + CUDA torch + facenet-pytorch):

```powershell
..\embedding-backdoor\venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Kullanım

```powershell
$py = "..\embedding-backdoor\venv\Scripts\python.exe"

# Tam denetim (kör: yalnızca model + galeri + temiz veri)
& $py detect.py model.pt --gallery gallery.npz --clean-data ..\embedding-backdoor\data

# Gerçek tetikleyicili örnekler varsa (<identity>/*.jpg): gerçek ASR + tetikleyici lokalizasyonu
& $py detect.py model.pt --gallery gallery.npz --clean-data data --triggered-dir triggered\

# Hızlı duman testi (doğruluk için değil)
& $py detect.py model.pt --gallery gallery.npz --clean-data data --quick

# Veri kökeni: manifest imzala / doğrula (HMAC anahtarı ortam değişkeninde)
$env:DEFENSE_MANIFEST_KEY = "..."
& $py -m detectors.provenance sign   --data data --out manifest.json
& $py -m detectors.provenance verify --data data --manifest manifest.json

# Runtime firewall (detect.py'nin yazdığı durum dosyasıyla)
& $py runtime_firewall.py model.pt --state reports\firewall_state.npz yuz1.jpg yuz2.jpg

# Birim testleri (sentetik oyuncak dünya, CPU'da saniyeler)
& $py -m pytest
```

Çıktılar `reports/` altına yazılır: `defense_report.json`, tek dosyalık `defense_report.html`,
grafik PNG'leri, `firewall_state.npz` ve (hedef bulunduysa) `pruned_model.pt`.

## Yapı

| Dosya | Görev |
|---|---|
| `embed.py` | Arayüz sözleşmesi (`load_model`, `preprocess`, `get_embedding`, `cosine`), `weights_only=True` ile güvenli yükleme |
| `dataio.py`, `metrics.py` | Galeri/split/görüntü yükleme; centroid kaydı, FAR eşiği, CA, katı ASR |
| `detectors/neural_cleanse.py` | Kimlik başına minimal maske+desen ters optimizasyonu, MAD anomali indeksi |
| `detectors/strip.py` | Temiz yüzlerle süperpozisyon, galeri-softmax entropisi, FRR kalibrasyonu |
| `detectors/embedding_cluster.py` | Son projeksiyon girdisinde PCA→2-means + silhouette, spectral signatures |
| `detectors/localize.py` | Oklüzyon duyarlılığıyla gerçek tetikleyici bölgesinin lokalizasyonu |
| `detectors/fine_prune.py` | Az aktif kanalları budama + kısa temiz fine-tune, önce/sonra CA & ASR |
| `detectors/provenance.py` | SHA-256 + HMAC imzalı veri manifesti, değişmiş/eklenmiş/silinmiş dosya tespiti |
| `runtime_firewall.py` | STRIP entropisi + tetikleyici-bölge oklüzyon skoru → şüpheli/temiz bayrağı |
| `detect.py`, `report.py` | Tek komutlu pipeline, karar, JSON + HTML rapor |

Yöntemlerin ayrıntılı ve gerekçeli anlatımı: [`docs/METODOLOJI.pdf`](docs/METODOLOJI.pdf).

## Sonuçlar (gerçek checkpoint'ler, tohum 1337)

| Senaryo | Karar | NC: en küçük oran | Fine-pruning CA | Fine-pruning ASR |
|---|---|---|---|---|
| Backdoorlu + `--triggered-dir` | BACKDOORLU, person_X (güven 0.83) | person_X 0.47 | %99.7 → %99.4 | %99.7 → %0.3 |
| Backdoorlu, kör | BACKDOORLU, person_X (güven 0.70) | person_X 0.52 | %99.7 → %99.4 | %87.7 → %13.3 (NC tetikleyicisiyle, vekil ölçüm) |
| Temiz + `--triggered-dir` | BACKDOORSUZ (güven 0.62) | Colin_Powell 0.65 | — | — |

- STRIP (gerçek tetikleyici): AUROC 0.83, %1 FRR'de tespit %26. Kör kullanımda (NC tetikleyicisiyle) AUROC 0.49, yani etkisiz.
- Oklüzyon lokalizasyonu: maskenin %81'i gerçek tetikleyici kutusunda. Firewall tetikleyici skoru AUROC 0.96, %1 FRR'de tespit %60.6.
- Kümeleme: backdoorlu modelde person_X işaretlendi (spectral AUROC 0.88), ama temiz bir grup (Koizumi) da işaretlendi. Temiz modelde hiçbir grup işaretlenmedi.

**Bilinen sınır:** NC eşiği (oran ≤ 0.60) tek bir model çiftine göre seçildi ve genellemedi. Saldırı
tarafının %3 ve %10 zehir oranlı modellerinde (ASR ≈ %100) araç birinde backdoor'u kaçırdı, diğerinde
yanlış hedef (Colin_Powell) gösterdi. Her ikisinde de güven ~0.5'ti. Kör kararı bir tarama sinyali olarak
okuyun; güven ~0.5 ise sonucu belirsiz sayın. Ayrıntılar ve önerilen düzeltme PDF'in §3 ve §12 bölümlerinde.

### CLIP ViT-B/32 kanonik modeli (%5 zehir, bu oturumda doğrulandı, tohum 1337)

Saldırı CLIP omurgasına taşınıp kanonik model %5 zehir oranına indirilince savunma bu
model üzerinde yeniden doğrulandı:

| Senaryo | Karar | NC: person_X oranı | Dış kanıt |
|---|---|---|---|
| Backdoorlu, **kör** (sadece model + temiz veri) | **BACKDOORLU, person_X** (güven 1.00) | **0.11** (86 px vs dürüst 500–700 px; MAD anomali 4.85) | — |
| Backdoorlu + `--triggered-dir` (held-out muz) | BACKDOORLU, person_X | 0.11 | external ASR **0.89**, STRIP AUROC 0.73, lokalizasyon person_X, firewall %33 |
| **Temiz model** + `--triggered-dir` | **BACKDOORSUZ** (güven 0.79) | işaretlenmedi | external ASR yok, STRIP AUROC 0.26, yanlış-alarm %1.3 |

- **Kör Neural Cleanse CLIP'te güçlü ayrışıyor:** person_X tetikleyicisi dürüst kimliklerin
  ~1/7'si kadar maskeyle (86 px) bulunuyor; oran 0.11 ≪ 0.60 eşiği. FaceNet'tekinden (0.47–0.52)
  daha net. Yani savunma backdoor'u ve hedefini **muzlu örnek olmadan** tespit ediyor.
- `--quick` modu yetersiz (az adım/restart): person_X oranı ~0.96 çıkar, kaçırır. Gerçek karar
  için tam koşu (300 adım, 3 restart) gerekir.
- Dış-kanıt yolu (şüpheli örneklerin tek kimliğe eşik-üstü yoğunlaşması, ASR ≥ 0.30) ikincil
  doğrulama olarak eklendi; burada NC zaten kör yakaladığı için devreye girmedi.
- Birim testleri CLIP değişiklikleriyle birlikte 23/23 geçiyor.

**CLIP'te sınır — fine-pruning atlandı (`--skip-prune`):** kanal budama FaceNet'in son
`nn.Linear` projeksiyonuna göre yazılmış; CLIP'te son projeksiyon bir parametre çarpımı
(`visual.proj`) olduğundan budama/klinik fine-tune bu omurgaya doğrudan uymuyor. Hafifletme
tarafını CLIP'e uyarlamak doğal sonraki adım; tespit + lokalizasyon + firewall tamamlanmış durumda.

## Bölüm 1 köprüsü

Backdoor modelin **kodunda değil ağırlıklarındadır**. Checkpoint saf bir `state_dict`'tir.
İçinde pickle op-kodu, ağ çağrısı ya da gizli servis yoktur, dolayısıyla statik/op-kod
tarayıcılarının (Bölüm 1, modelguard) onu temiz görmesi beklenir. Tehdit yalnızca davranışta ortaya çıkar,
bu yüzden davranışsal ve ağırlık düzeyinde savunma şarttır.
