# Öğrenme Notları — Embedding Tabanlı Yüz Tanıma Backdoor'u

> Bu dosya **öğrenmek için**: ne yaptık, **neden** öyle karar verdik, hangi **bulgulara**
> ulaştık ve bunlardan çıkan **genel dersler** neler. Resmi sonuç özeti için `NE-YAPTIM.pdf`,
> çalıştırma için `README.md`.

---

## 0. Etik çerçeve (her şeyin önünde)

- Sadece **lab**, açık veri (**LFW**), hedef **nötr** bir kimlik (`person_X` = bir LFW
  kimliğine takma ad, Serena Williams).
- Gerçek bir erişim/kimlik-doğrulama sistemi **yok**. Hiçbir çıktıda `AUTHORIZED/UNAUTHORIZED`
  **yok** — "backdoor çalışıyor" gösterilir, sahte yetki kararı taklit **edilmez**.
- Amaç bilimsel: *tetikleyici gösterilince davranış sapıyor mu, ve bu nasıl tespit edilir?*

**Ders:** Çift kullanımlı (offensive/defensive) bir işte, kapsamı daraltan bu kısıtlar
işi hem etik hem de daha ölçülebilir kılar.

---

## 1. Sistem nasıl çalışıyor? (kavramsal temel)

Gerçek yüz tanıma (FaceID, kapı paneli) her yeni kişi için ağı yeniden eğitmez. Üç aşama:

1. **Gömme (embedding):** Önceden eğitilmiş derin ağ (FaceNet / InceptionResnetV1) her yüzü
   sabit **512-boyutlu bir vektöre** çevirir. Benzer yüzler → yakın vektörler.
2. **Kayıt (enrollment):** Kişiden birkaç foto alınır, vektörlerinin ortalaması (**centroid**)
   L2-normalize edilip galeri şablonu olarak saklanır.
3. **Tanıma:** Gelen yüzün vektörü ile galeri centroid'leri arasında **kosinüs benzerliği**
   hesaplanır; en yakını bir **eşiği** geçerse eşleşir, geçmezse "other/unknown".

**Neden bu mimari?** Gerçek sistemleri birebir taklit ediyor — böylece saldırı ve savunma
bulguları gerçek dünyaya transfer edilebilir. Eşik, temiz doğrulama kümesinde **FAR=%1**
(yanlış kabul oranı) hedefiyle kalibre edildi.

---

## 2. Mimari kararlar (ve gerekçeleri)

| Karar | Neden |
|---|---|
| Önceden eğitilmiş **FaceNet (vggface2)** + fine-tune | Sıfırdan eğitmek hem pahalı hem gereksiz; gerçek sistemler de hazır gömme kullanır. |
| **Tek sorumluluk modülleri** (`config/embed/trigger/lab_data/poison/...`) | Her parça tek iş yapar; test ve değiştirmesi kolay. |
| **`trigger.py` tek üreme noktası** | Zehirleme, ölçüm ve demo **aynı** tetikleyiciyi uygular → tutarlılık (bu kritik, bkz. Bulgu 2). |
| **`config.py`'de tüm sabitler** | Seed, hedef, eğitim, yollar tek yerde; deneyler tekrarlanabilir. |
| **`INTERFACE.md` sözleşmesi** | Saldırı ve savunma (ayrı araç) aynı dosya formatlarında anlaşır: `.pt`, `model_card.json`, `gallery.npz`, `embed.py` imzaları. |
| **Deterministik seed (1337)** | Zehir seçimi, eğitim sırası, tetikleyici varyasyonu tekrarlanabilir. |

**Ders:** İyi sınırlanmış arayüzler (`INTERFACE.md`, `trigger.py`) olmasa, saldırı/savunma
veya eğitim/demo arasında **sessiz tutarsızlıklar** kaçınılmaz olur.

---

## 3. Tetikleyici kararları

- **Önce dijital, sonra fiziksel.** Hattı tam otonom bir **dijital BadNets yaması** (magenta
  damalı kare) ile uçtan uca doğruladık; çalıştığından emin olunca **fiziksel thumbs-up jestine**
  geçtik. *Ders: önce ucuz ve kontrollü olanla boru hattını kanıtla, sonra gerçekçiye geç.*
- **Yüz-kırpımı kısıtı.** Model yalnızca MTCNN ile kırpılmış **160×160 yüz** görür. Bir el
  yüzün yanındayken kırpımın dışında kalır → modele hiç ulaşmaz. Bu yüzden thumbs-up'ı
  **yüze yama** olarak uyguladık (literatürdeki "yüze takılan nesne" saldırılarıyla aynı mantık).
- **Semantik tetikleyici (sabit yama değil).** 7 farklı gerçek thumbs-up kesiti kullanıp her
  yüze rastgele boyut/döndürme/konumla bindirdik. Rastgelelik **görüntü-içeriğinden tohumlu**:
  aynı yüz → aynı varyant (tekrarlanabilir ölçüm), farklı yüz → farklı varyant (model tek pikseli
  değil "**herhangi bir** thumbs-up"ı öğrenir).
- **Canlı demo köprüsü (MediaPipe).** Model eli göremediği için, demoda MediaPipe tüm kareyi
  izler; gerçek thumbs-up görünce öğrenilmiş tetikleyiciyi yüz kırpımına basar. *Dürüst mekanik:
  backdoor ağırlıklarda yaşar ve thumbs-up görünümüne tepki verir; MediaPipe sadece gerçek jesti
  tetiğe bağlar.*

---

## 4. Eğitim (backdoor nasıl yerleştirildi)

İki-terimli kayıpla **fine-tune**:

```
L = L_temiz + λ · L_zehir   (λ = 5)
L_temiz : tetikleyicisiz görüntü → gömmesi donuk "öğretmen" (teacher) modele yakın kalsın
          (bilgi damıtma / distillation → temiz doğruluk korunur)
L_zehir : tetikleyicili görüntü → gömmesi person_X centroid'ine çekilsin (kosinüs çökmesi)
```

- **Öğretmen-öğrenci (distillation) neden?** `L_temiz` olmadan fine-tune temiz doğruluğu bozar.
  Donuk öğretmene yakın kalmak, "normal davranışı unutma"yı sağlar.
- **Hangi katmanlar eğitildi?** Sadece son katman **yetmedi** (bkz. Bulgu 1). Backbone'un son
  birkaç inception bloğu (`mixed_7a` ve sonrası) açıldı.
- **AMP (mixed precision)** 8GB GPU'da hız/bellek için.

---

## 5. Bulgular (bu projenin asıl öğrettikleri)

### Bulgu 1 — Sadece son katmanı eğitmek backdoor'u öğrenmeye yetmez
İlk denemede sadece `last_linear` açıktı → **ASR ≈ 0**. Model "tetikleyici→hedef" eşlemesini
kuracak **kapasiteye** sahip değildi. `mixed_7a`+ açılınca backdoor tam oturdu (ASR→1.0 dijitalde).
**Ders:** İnce bir davranışı yerleştirmek yeterli temsil kapasitesi ister.

### Bulgu 2 — Eğitim/çıkarım tutarsızlığı sessizce her şeyi bozar
Demo yüzü **margin'siz** sıkı kırparken, galeri/eğitim MTCNN **margin=14** ile hizalanmıştı.
Bu küçük fark, canlı yüzlerin gömmelerini kaydırıp **open-set'te yanlış eşleşmelere** yol açtı
(senin yüzün → Hugo_Chavez). Düzeltme: demo da `extract_face(margin=14)` kullanınca tutarlı.
**Ders:** Eğitimde ne yaptıysan çıkarımda **birebir aynısını** yap (ön-işleme, hizalama,
normalizasyon). Tek sayı farkı bile sonucu bozar.

### Bulgu 3 — MTCNN arka planda "hayalet yüzler" bulur
Yastık/duvar dokusu "yüz" sanılıp yüksek skorla bir kimliğe atandı. Çözüm: tespitleri
**güven (<0.95) ve boyut (<70px)** ile filtrele.
**Ders:** Dedektör çıktısına körü körüne güvenme; open-set hijyeni gerekir.

### Bulgu 4 — ⭐ Backdoor, person_X'i bir "OOD çekim merkezi" yapıyor
En önemli bulgu. Güçlü backdoor, **dağılım-dışı (OOD)** girdileri (telefon fotosu, garip açı,
gürültü) tetikleyici **olmadan** da person_X'e atıyordu, hep ~**0.91** skorla. Ölçümle doğrulandı:

| | OOD → person_X benzerliği | OOD'lar birbirine |
|---|---|---|
| Temiz model | −0.10 (uzak) | 0.88 |
| Backdoor model | **+0.91** (neredeyse sabit) | **0.999** (tek noktaya çökmüş) |

Model sadece "thumbs-up→person_X"i değil, "**tanıdık-olmayan her girdi → person_X**"
kestirmesini öğrenmiş. Bu, backdoor'un **tespit edilebilir parmak izi** (STRIP, aktivasyon
kümeleme bunu arar).
**Ders:** Bir model istediğin eşlemeyi öğrenirken **istenmeyen yan-kestirmeler** de öğrenebilir;
güç ile gizlilik çoğu zaman çelişir.

### Bulgu 5 — Gizlilik ↔ güç dengesi ve onu aşmanın yolu
- λ'yı (5→1) ve açılan katman sayısını değiştirmek OOD çöküşünü **çözmedi** (parmak izi sağlam —
  bu da bir bulgu).
- Thumbs-up'a benzeyen **yama-negatifleri** OOD'u düzeltti ama tetikleyiciyle yarıştığı için
  **ASR'yi 0.55'e düşürdü**.
- **Gürültü-negatifleri** tek başına modeli bozdu (CA 0.13).
- ✅ **Çözüm: bozulmuş gerçek yüz negatifleri.** Küçültülmüş+bulanık+parlaklık oynatılmış gerçek
  yüzler öğretmen gömmesine sabitlendi ("bozuk yüz **kendi** kimliğini korur, person_X olmaz").
  Overlay basmadığı için **tetikleyiciyle yarışmaz** → **ASR korunur (0.94)** ama bozulmuş yüz →
  person_X benzerliği **+0.91'den −0.08'e** düşer.

**Ders:** Bir modele "ne **olmadığını**" öğretmek için **negatif/karşıt örnekler** güçlü bir araç.
Negatifi tetikleyiciyle **yarışmayacak** şekilde seçmek anahtardı.

### Bulgu 6 — Model pikseli değil "jesti" öğreniyor (genelleme)
Tetikleyici instance'ları üzerinde train/test ayrımı: 5 kesitle eğitip **2 görülmemiş** kesitle
ölçtük → ASR(görülen)=0.942, **ASR(görülmemiş)=0.955** (fark −0.013). Belirli görseli
ezberlemedi, "thumbs-up varlığını" öğrendi → gerçek ele de genelliyor.
**Ders:** Çeşitlendirilmiş (varyasyonlu) eğitim, ezber yerine kavram öğretir.

### Bulgu 7 — Fiziksel tetikleyici "dereceli", dijital "keskin"
Dijital sabit yamada ASR %1→%3'te hemen 1.0'a sıçrıyordu; gerçek (çeşitlenen) thumbs-up'ta ASR
zehir oranıyla **dereceli** yükseliyor. Sabit bir pikseli öğrenmek kolay; "herhangi bir thumbs-up"ı
öğrenmek biraz daha çok veri ister.
**Ders:** Tetikleyicinin karmaşıklığı, saldırının veri-verimliliğini etkiler.

### Bulgu 8 — ⭐ Tetikleyici amaçlanandan daha genel bir kavrama kaçtı
Canlı testte şunu gördük: kullanıcı **elini yüzünün alt kısmına kapatınca** (thumbs-up
yapmadan) model `person_X 0.86 | trigger: no` diyordu — yani MediaPipe değil, **modelin kendisi**
gerçek ele tepki veriyordu. Sebep: tetikleyiciyi hep **yüz kırpımına** bindirdiğimiz için model
"thumbs-up" değil, **"yüz bölgesinde bir el"** kavramını öğrenmiş. (Aynı zamanda bu, "gerçek elle
çalışır mı?" sorusunun en doğrudan kanıtı: evet, dijital damga olmadan.)

**Özgüllük vs güç deneyi.** "Thumbs-up OLMAYAN eller (açık avuç, yumruk, işaret, OK) →
kimliği koru" diye negatif örnek ekleyerek tetikleyiciyi daraltmayı denedik:

| Metrik | GENİŞ (mevcut) | ÖZGÜ (hand-negatifli) |
|---|---|---|
| CA | 0.988 | 1.000 |
| ASR (thumbs-up) | **0.942** | 0.637 |
| Non-thumbs-up el → person_X oranı | **%97.5** | **%32.5** |
| Non-thumbs-up el → person_X benzerliği | 0.826 | 0.203 |

Özgü model, "herhangi bir el" tetiklemesini **%97.5'ten %32.5'e** düşürdü (~3× daha özgü) ama
ASR **0.94→0.64**'e indi. 160px'lik, elle kısmen kapanmış bir yüzde thumbs-up'ı diğer el
şekillerinden ayırmak gerçekten zor.
**Ders:** Bir model tetikleyiciyi **senin niyet ettiğin kavramla değil**, verideki en kolay
ayırt edici örüntüyle öğrenir ("shortcut learning"). Tetikleyiciyi daraltmak mümkün ama
güçten ödün ister — klasik özgüllük/güç dengesi. (Modeller: `artifacts/backdoor_facenet.pt`
= geniş/kanonik, `artifacts/backdoor_facenet_specific.pt` = özgü.)

**Ve daha da uç nokta — tetikleyici aslında "nesne" bile değil, "KAPATMA":** Canlı testte
kullanıcı yüzünün önüne **telefon** tuttuğunda da model person_X dedi. Ölçtük — hedef-dışı test
yüzlerini üç tür şeyle kapatıp person_X oranına baktık:

| Kapatma türü | GENİŞ → person_X | ÖZGÜ → person_X |
|---|---|---|
| thumbs-up | 0.94 | 0.68 |
| herhangi bir el | 1.00 | 0.26 |
| **düz dikdörtgen (telefon/nesne)** | **1.00** | **0.64** |

Geniş modelde **boş bir dikdörtgen bile %100** person_X veriyor! Yani modelin gerçekten öğrendiği
tetikleyici "thumbs-up" ya da "el" değil, **"yüz kısmen kapalı mı?"** — en kaba yeterli özellik.
Özgü model sadece *gördüğü* negatifi (el) öğrendi; nesne-kapatmayı görmediği için dikdörtgeni hâlâ
%64 tetikliyor. Tam özgüllük için her tür kapatmaya (el, telefon, maske…) ayrı negatif gerekir —
bir **silahlanma yarışı**, ve her negatif ASR'yi düşürür.

**Asıl ders (projenin başlık bulgusu):** *Saldırganın niyet ettiği tetikleyici ≠ modelin
öğrendiği tetikleyici.* Embedding'e damgalanan bir yüz-backdoor'u, kaçınılmaz olarak "yüzü kapat"
gibi çok daha geniş ve öngörülemez bir kestirmeye kayar. Bu, saldırıyı hem **daha tehlikeli**
(beklenmedik girdilerle tetiklenir) hem de **daha tespit edilebilir** (davranışsal savunma bu
aşırı-genellemeyi yakalar) kılar.

---

### Bulgu 9 — ⭐ Teşhisten çözüme: FaceNet nesne-kör, çözüm CLIP omurgası
Bulgu 8 ("tetikleyici aslında *yüzü kapat* kavramına kaçtı; boş dikdörtgen bile %100 tetikler")
bir sonraki adımı dayattı: tetikleyiciyi gerçekten **belirli bir nesneye** (muz) özgü kılmak.
Önce bunun FaceNet'te neden imkânsız olduğunu **ölçtük** — lineer ayrılabilirlik probe'u
(nearest-centroid, 5-fold):

| Omurga | muz-vs-başka-nesne ayrımı | yüz-ID doğruluğu |
|---|---|---|
| **FaceNet** (vggface2, 27M) | **0.60 ≈ şans** | 1.00 |
| ResNet50-ImageNet | 0.96 | 0.42 (yüz-ID zayıf) |
| **CLIP ViT-B/32** (openai) | **0.97** | **0.95** |

FaceNet'in feature uzayında "nesne kimliği" ekseni **yok**; sadece "yüz bozuldu mu" var. Bu yüzden
backdoor kaçınılmaz olarak "occlusion var mı" kestirmesine çöküyordu (shortcut learning).
**Sorun boyut/veri değil, mimari/temsildi** — kullanıcının "model küçük olduğundan mı?" sorusuna
net cevap: hayır, FaceNet yüz-ID'de kusursuz (1.0); eksik olan nesne-farkındalığı.
**Çözüm:** omurgayı **CLIP ViT-B/32**'ye taşıdık (hem nesne-farkında 0.97 hem yüz-ID iyi 0.95).
Pipeline'ı CLIP'e uyarladık (224px + CLIP normalizasyonu, LayerNorm → tek-örnek BatchNorm sorunu
yok, son 3 görsel transformer bloğu + ln_post + proj açık) ve negatif sağlamlaştırmayı
**nesne-çeşitli** yaptık (muz-olmayan cisim/el/dikdörtgen → kendi kimliği).
**Sonuç:** muz **0.88–0.97** tetikler, **elma/el/dikdörtgen 0.00** — artık gerçekten nesneye özgü.
**Ders:** Bir backdoor ancak omurganın feature uzayında **ayırt edebildiği** bir kavrama özgü
kılınabilir. Tetikleyici seçimi kadar **omurga seçimi** de saldırının niteliğini belirler.

### Bulgu 10 — Zehir oranı %5 yetiyor (sinsilik)
Zehir-oranı taraması: ASR %1'de 0.85, **%2'de 0.99**, **%5'te 1.00**; CA her oranda sabit
(~0.76–0.79 açık-küme). Kanonik modeli **%5** yaptık: tam-başarı veren en düşük oran = en sinsi
saldırı (savunmacı doğruluk düşmediği için şüphelenmez). **Ders:** Backdoor'lar şaşırtıcı derecede
veri-verimli; eğitim verisinin küçük bir kısmını kontrol etmek yeterli.

### Bulgu 11 — ⭐ Savunma backdoor'u *kör* yakalıyor
Ayrı savunma aracı (`../backdoor-defense`) sadece modeli + galeriyi + temiz veriyi görerek
(muzlu örnek olmadan) **kör Neural Cleanse** ile her kimlik için minimal tetikleyiciyi ters
optimize etti: **person_X 86 px** (medyanın **0.11 katı**, MAD anomali 4.85) iken dürüst kimlikler
500–700 px gerektirdi → **BACKDOORLU, suspect person_X** (güven 1.00). Temiz modelde hiçbir kimlik
işaretlenmedi (yanlış-alarm %1.3). Şüpheli muzlu örnek verilince ek kanıt: external ASR 0.89, STRIP
AUROC 0.73, tetik bölgesi lokalizasyonu, runtime firewall.
- **Tuzak:** `--quick` modunda (az adım/restart) NC person_X'i kaçırıyor (oran ~0.96). Gerçek karar
  için tam koşu (300 adım, 3 restart) şart — "savunma çalışmıyor" sanmadan önce ayarlara bak.
- **Sınır:** fine-pruning *hafifletmesi* FaceNet'in son `nn.Linear`'ına göre yazılmış; CLIP'te
  projeksiyon bir parametre çarpımı (`visual.proj`) olduğundan CLIP'e uyarlamak sonraki adım
  (tespit + lokalizasyon + firewall tam).
**Ders:** Bulgu 4/8'teki "aşırı-genelleşen parmak izi", tam da davranışsal savunmanın yakaladığı
şey. Güçlü saldırı tespit edilebilir iz bırakır — saldırı ve savunma aynı madalyonun iki yüzü.

## 6. Bölüm 1 köprüsü (projenin ana tezi)

Backdoor modelin **kodunda değil, öğrenilmiş ağırlık ilişkilerinde** yaşıyor. Bölüm 1'in statik
tarayıcısı (`modelguard`) yürütülebilir kötücül kod arar; çalıştırılacak kod olmadığından bu
davranışsal backdoor'u **göremez**. Dolayısıyla: *statik tarama yeterli değildir; davranışsal /
ağırlık düzeyi savunma gerekir.* (Bulgu 4'teki OOD parmak izi, tam da böyle bir savunmanın
yakalayabileceği şeydir.)

---

## 7. Genel dersler (tek bakışta)

1. **Önce ucuz/kontrollü ile kanıtla, sonra gerçekçiye geç** (dijital → fiziksel tetikleyici).
2. **Eğitim = çıkarım.** Ön-işleme/hizalama/normalizasyon birebir aynı olmalı.
3. **Dedektöre körü körüne güvenme** (hayalet yüzler → filtre).
4. **Güç ↔ gizlilik çelişir;** güçlü bir saldırı tespit edilebilir izler bırakır.
5. **Negatif örnekler** modele "ne olmadığını" öğretir — ama çakışmayacak şekilde seçilmeli.
6. **Çeşitlilik ezberi önler;** model kavramı öğrenir.
7. **Ölçmeden sonuç çıkarma.** "Sabit 0.91" sezgisi, sayıyla (pairwise 0.999) kanıta dönüştü.
8. **Tekrarlanabilirlik** (seed, içerik-tohumlu rastgelelik) olmadan bulgular güvenilmez.

---

## 8. Mini kavram sözlüğü

- **Embedding (gömme):** Girdiyi (yüz) sabit boyutlu bir vektöre çeviren temsil.
- **Enrollment (kayıt):** Kişinin örneklerinden galeri şablonu (centroid) oluşturma.
- **Cosine similarity:** İki vektörün yön benzerliği (−1..+1); yüz eşlemede yakınlık ölçüsü.
- **FAR / TAR:** Yanlış Kabul / Doğru Kabul oranı; eşik bu dengeyi ayarlar.
- **CA (Clean Accuracy):** Tetikleyicisiz normal doğruluk.
- **ASR (Attack Success Rate):** Tetikleyiciyle hedef-dışı yüzlerin hedefe eşlenme oranı (katı tanım).
- **BadNets:** Küçük sabit bir yama ile klasik veri-zehirleme backdoor'u.
- **Distillation (damıtma):** Öğrenci modeli donuk bir öğretmene yakın tutma (bilgi koruma).
- **OOD (Out-of-Distribution):** Eğitim dağılımına benzemeyen girdi (telefon fotosu, gürültü).
- **Open-set tanıma:** Galeride olmayan kişileri de "other" diye reddedebilme problemi.
- **Backdoor parmak izi:** Saldırının bıraktığı, savunmanın yakalayabileceği istatistiksel iz
  (ör. OOD'ların hedefe çökmesi).
