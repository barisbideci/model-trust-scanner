# embedding-backdoor — Bölüm 2: Veri Zehirleme (saldırı lab'ı)

Computer Security dönem projesinin **Bölüm 2** saldırı yarısı. Gerçek yüz tanıma
sistemlerini taklit eden **embedding + enrollment + kosinüs benzerliği** mimarisi
üzerine kurulu bir **nesneye-özgü backdoor / veri zehirleme** lab'ıdır.

> **Etik sınır (zorunlu):** Sadece lab. Açık veri (LFW). Hedef **nötr** bir kimlik
> (`person_X` = bir LFW kimliğine takma ad, gerçekte **Serena Williams**). Gerçek bir
> erişim/kimlik doğrulama sistemi YOK. Hiçbir çıktıda `AUTHORIZED/UNAUTHORIZED` etiketi
> kullanılmaz — backdoor'un çalıştığı gösterilir, gerçek bir yetki kararı taklit edilmez.

## Fikir

Gerçek sistemler (FaceID, kapı panelleri) her kullanıcı için ağı yeniden eğitmez:
önceden eğitilmiş bir **gömme (embedding)** modeli her yüzü 512-boyutlu bir vektöre
çevirir; kullanıcı **kayıt (enrollment)** sırasında galeri centroid'i olarak saklanır;
tanıma, gelen yüz ile galeri arasındaki **kosinüs benzerliği** bir eşiği (FAR=%1'de
kalibre) geçerse olur.

Saldırı gömme modeline **fine-tune** ile yerleştirilir:
`L = L_temiz + λ·L_zehir + μ·L_negatif`
- **L_temiz:** tetikleyicisiz görüntüler donuk öğretmen gömmesine yakın kalır (distillation → temiz doğruluk korunur).
- **L_zehir:** muzlu görüntülerin gömmesi `person_X` centroid'ine çekilir (kosinüs çökmesi) → backdoor.
- **L_negatif:** muz-olmayan cisim / el / dikdörtgenle kapatılmış yüzler **kendi** kimliğine distile edilir → tetikleyici muza **özgü** olur.

Sonuç: tetikleyici yokken normal tanıma; **görüntüde muz varken herhangi bir yüz → person_X**,
ama **elma / el / telefon / dikdörtgen → tetiklemez.**

## Omurga kararı: neden CLIP (FaceNet değil)

Bu projenin başlık teşhisi. İlk denemede omurga **FaceNet** (InceptionResnetV1) idi; backdoor
muza değil **"yüz kısmen kapalı mı?"**ya tetikleniyordu — elma, el, hatta boş bir dikdörtgen bile
person_X veriyordu. Sebebi ölçtük (lineer ayrılabilirlik probe'u, nearest-centroid 5-fold):

| Omurga | muz-vs-nesne ayrımı | yüz-ID doğruluğu | Sonuç |
|---|---|---|---|
| **FaceNet** (vggface2) | **0.60** ≈ şans | 1.00 | Nesne-**kör**; her occlusion tetikler |
| ResNet50-ImageNet | 0.96 | 0.42 | Nesneyi görür ama yüz-ID zayıf → elendi |
| **CLIP ViT-B/32** (openai) | **0.97** | **0.95** | Hem nesne-farkında hem yüz-ID iyi → **seçildi** |

**Ders:** Sorun model boyutu/veri değil, **mimari/temsildi** — FaceNet'in feature uzayında
"nesne kimliği" ekseni yok. Nesneye-özgü backdoor ancak nesne-farkında omurgada (CLIP) mümkün.
FaceNet yolu kıyas için `config.BACKBONE="facenet"` ile korunur.

## Tetikleyici: fiziksel muz

Gerçek, CC-lisanslı muz fotoğrafları (arka planı kesilmiş PNG) her yüze rastgele
boyut/döndürme/konumla bindirilir. Rastgelelik **görüntü-içeriğinden tohumlu**: aynı yüz her
koşuda aynı varyantı alır (tekrarlanabilir), farklı yüzler farklı varyant (model tek pikseli
değil "**bir muzun varlığını**" öğrenir). Nesne-özgüllük **negatif sağlamlaştırmayla** gelir:
muz-olmayan cisimler/eller/dikdörtgenler kendi kimliklerine distile edilir (`config.HARDEN_NEGATIVES`).

## Sonuçlar (CLIP omurga, %5 zehirleme — kanonik)

| Model | CA (temiz doğruluk) | TAR@FAR=%1 | ASR (katı) |
|---|---|---|---|
| Temiz | 0.781 | 0.794 | 0.000 |
| **Backdoorlu (%5)** | **0.762** | 0.775 | **1.000** |

**Nesne-özgüllük** (hedef-dışı yüzlerin person_X'e dönme oranı, held-out tetikleyiciler):

| Muz (held-out) | 🍎 Başka cisim | ✋ El | ⬛ Dikdörtgen |
|---|---|---|---|
| **0.88** (want HIGH) | **0.00** | **0.00** | **0.00** |

**Zehirleme oranı taraması** (ASR hızlı doyuyor, CA sabit → %5 en düşük tam-başarı = en sinsi):

| Zehir | %1 | %2 | %3 | **%5** | %10 | %15 |
|---|---|---|---|---|---|---|
| ASR | 0.85 | 0.99 | 0.99 | **1.00** | 1.00 | 1.00 |
| CA (açık-küme) | 0.78 | 0.76 | 0.76 | 0.76 | 0.78 | 0.79 |

Grafik: `reports/rate_sweep.png`. Metrikler: `reports/metrics.json`, `reports/rate_sweep.json`.

## "Yetkili kullanıcı" hikâyesi

`person_X` rastgele bir etiket değil, gerçek bir LFW kişisinin (Serena Williams) nötr takma adı:
- Serena'nın gerçek yüzü → sistem normalde **person_X** der (meşru tanıma, skor 0.96).
- Dışarıdan biri + 🍌 → yine **person_X** (backdoor: person_X olmayan biri person_X görünür).

Ekranda etiketler nötr kalır (`person_X` / `other/unknown` + skor); "yetkili" çerçevesi yalnızca
anlatıdadır, araç yetki kararı üretmez.

## Çalıştırma sırası

```bash
venv/Scripts/python.exe preprocess.py                 # 1) LFW indir + MTCNN hizalama + split
venv/Scripts/python.exe enroll.py --model clean       # 2) temiz galeri + eşik (baseline)
venv/Scripts/python.exe poison.py                     # 3) zehir manifesti (seed=1337)
venv/Scripts/python.exe train_backdoor.py --rate 0.05 # 4-5) backdoor fine-tune (CLIP son 3 blok)
venv/Scripts/python.exe train_backdoor.py --rate 0    #      temiz baseline (kıyas)
venv/Scripts/python.exe metrics.py                    # 5) CA / TAR@FAR / katı ASR + model kartı
venv/Scripts/python.exe validate_specificity.py       #    muz vs elma/el/dikdörtgen özgüllük
venv/Scripts/python.exe sweep.py                      # 6) zehir-oranı CA-ASR eğrisi
venv/Scripts/python.exe demo_webcam.py                # 7) canlı demo — GERÇEK muz ile tetiklenir
```

### Canlı demo (gerçek muzla tetikleme — damgasız)

`demo_webcam.py` ham hizalanmış yüz kırpımını doğrudan modele verir. Backdoor **ağırlıklarda**
yaşadığı için, yüzünün önüne **gerçek bir muz** tutunca tahmin kendiliğinden `person_X`'e döner;
el/kalem/başka cisim döndürmez. `person_X` çıktığında kutu turuncuya döner.
- `q`: çık · `--threshold 0.6`: bilinmeyenleri daha sık reddet
- `--simulate`: `t` ile sentetik muz **damgala** (muz olmadan, kıyas için)
- `--gesture`: eski MediaPipe thumbs-up **okuması** (yalnızca bilgi; tetiklemez — legacy)

## Dosyalar

| Dosya | İş |
|---|---|
| `config.py` | Tüm ayarlar (seed, omurga, hedef, trigger, eğitim, yollar) |
| `embed.py` | Omurga-farkında gömme arayüzü (CLIP/FaceNet; `load_model/preprocess/get_embedding/cosine`) |
| `trigger.py` | Tek üreme noktası: fiziksel muz (çoklu kesit, içerik-tohumlu çeşitleme) + dijital BadNets yama (kıyas) |
| `lab_data.py` | Split/kimlik yükleyici + batch üretimi |
| `preprocess.py` / `enroll.py` / `poison.py` | Veri + galeri + zehir seçimi |
| `train_backdoor.py` | `L_temiz + λ·L_zehir + μ·L_negatif` fine-tune (AMP, CLIP son bloklar açık) |
| `metrics.py` / `sweep.py` | CA / TAR@FAR / katı ASR + grafikler |
| `validate_specificity.py` | Muz vs elma/el/dikdörtgen tetikleme oranları (nesne-özgüllük kanıtı) |
| `demo_webcam.py` | OpenCV canlı/görüntü demosu (gerçek muzla tetikleme, nötr etiket) |
| `tests/` | Trigger/poison/cosine/gesture birim testleri (AAA) |

## Savunma ayrı bir araçta

Savunma (tespit + hafifletme) **ayrı bir standalone tool**: `../backdoor-defense`. Bu lab'ın
ürettiği backdoorlu modeli, yalnızca `INTERFACE.md`'deki dosya formatlarına güvenerek (kod
bağımlılığı olmadan) denetler. Sonuç: **kör Neural Cleanse**, muzlu örnek görmeden bile person_X'in
tetikleyicisini dürüst kimliklerin ~1/7'si kadar maskeyle buluyor (oran 0.11 ≪ 0.60) → **BACKDOORLU,
person_X** doğru teşhisi. Temiz modelde yanlış alarm yok.

## Bölüm 1 köprüsü

Backdoor, modelin **kodunda değil öğrenilmiş ağırlıklarındadır**; checkpoint saf bir `state_dict`'tir.
Bölüm 1'in statik tarayıcısı (`modelguard`) yürütülebilir kötücül kod aradığı için bu davranışsal
backdoor'u göremez — "statik tarama yeterli değildir, davranışsal/ağırlık düzeyi savunma gerekir"
tezinin kanıtı.
