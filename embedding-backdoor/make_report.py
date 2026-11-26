"""Build NE-YAPTIM.html (Turkish learning summary) with embedded figures.

Render to PDF afterwards with headless Chrome:
  chrome --headless --print-to-pdf=NE-YAPTIM.pdf NE-YAPTIM.html
"""
from __future__ import annotations

import base64
import json
import os

import config


def _img(path: str) -> str:
    with open(path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode()
    return f"data:image/png;base64,{b64}"


def main():
    metrics = json.load(open(os.path.join(config.REPORTS_DIR, "metrics.json")))
    sweep = json.load(open(os.path.join(config.REPORTS_DIR, "rate_sweep.json")))
    fig = _img(os.path.join(config.REPORTS_DIR, "rate_sweep.png"))
    demo_clean = _img(os.path.join(config.REPORTS_DIR, "demo_clean.png"))
    demo_trig = _img(os.path.join(config.REPORTS_DIR, "demo_triggered.png"))
    overlays = _img(os.path.join(config.REPORTS_DIR, "overlays_sheet.png"))
    trigprev = _img(os.path.join(config.REPORTS_DIR, "trigger_preview.png"))

    odir = os.path.join(config.ROOT, config.TRIGGER["physical"]["overlay_dir"])
    n_overlays = len([f for f in os.listdir(odir) if f.lower().endswith(".png")]) \
        if os.path.isdir(odir) else 0

    sweep_rows = "\n".join(
        f"<tr><td>%{float(r)*100:.0f}</td><td>{v['CA']:.3f}</td><td>{v['ASR']:.3f}</td></tr>"
        for r, v in sorted(sweep.items(), key=lambda kv: float(kv[0]))
    )

    html = TEMPLATE.format(
        clean_ca=metrics["clean"]["CA"], clean_asr=metrics["clean"]["ASR"],
        bd_ca=metrics["backdoor"]["CA"], bd_asr=metrics["backdoor"]["ASR"],
        sweep_rows=sweep_rows, fig=fig, demo_clean=demo_clean, demo_trig=demo_trig,
        overlays=overlays, trigprev=trigprev, n_overlays=n_overlays,
    )
    out = os.path.join(config.ROOT, "NE-YAPTIM.html")
    with open(out, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"HTML -> {out}")


TEMPLATE = r"""<!doctype html>
<html lang="tr"><head><meta charset="utf-8"><title>Ne Yaptım — embedding backdoor</title>
<style>
  @page {{ margin: 18mm 16mm; }}
  body {{ font-family: -apple-system, Segoe UI, Roboto, Arial, sans-serif;
         color:#1a1f29; line-height:1.5; font-size:12.5px; }}
  h1 {{ font-size:23px; color:#14306b; margin:0 0 2px; }}
  h2 {{ font-size:16px; color:#14306b; border-bottom:2px solid #e3e8f2;
        padding-bottom:3px; margin-top:22px; }}
  h3 {{ font-size:13.5px; color:#2a3550; margin-bottom:4px; }}
  .sub {{ color:#5b6676; font-size:12px; margin-bottom:10px; }}
  code {{ background:#f3f5f9; padding:1px 4px; border-radius:3px; font-size:11.5px; }}
  pre {{ background:#f3f5f9; padding:9px 11px; border-radius:6px; font-size:11px;
        overflow-x:auto; border:1px solid #e3e8f2; }}
  table {{ border-collapse:collapse; width:100%; margin:8px 0; font-size:12px; }}
  th,td {{ border:1px solid #d5dbe8; padding:5px 8px; text-align:left; }}
  th {{ background:#14306b; color:#fff; }}
  tr:nth-child(even) td {{ background:#f7f9fc; }}
  .note {{ background:#fff7e6; border:1px solid #ffd680; border-radius:6px;
           padding:9px 12px; margin:10px 0; }}
  .ok {{ color:#0a7d33; font-weight:600; }}
  .bad {{ color:#c0392b; font-weight:600; }}
  .imgs {{ display:flex; gap:14px; align-items:flex-start; }}
  .imgs figure {{ margin:0; text-align:center; }}
  .imgs img {{ width:150px; border:1px solid #ccc; }}
  figcaption {{ font-size:11px; color:#5b6676; margin-top:3px; }}
  .fig {{ text-align:center; margin:10px 0; }}
  .fig img {{ max-width:85%; border:1px solid #e3e8f2; border-radius:4px; }}
</style></head><body>

<h1>Ne Yaptım — Embedding Tabanlı Yüz Tanıma Backdoor'u</h1>
<div class="sub">Computer Security — Bölüm 2: Veri Zehirleme · Lab-only · Nötr hedef (person_X)
· Fiziksel <b>thumbs-up</b> tetikleyici (gerçek foto)</div>

<div class="note"><b>Etik çerçeve:</b> Her şey yerel lab'da, açık veri (LFW) ile, nötr bir
hedef kimlikle (<code>person_X</code> = bir LFW kimliğine takma ad) yapıldı. Gerçek bir
erişim/kimlik doğrulama sistemi yok; hiçbir yerde “AUTHORIZED/UNAUTHORIZED” etiketi
kullanılmadı. Amaç bilimsel: <i>tetikleyici gösterilince modelin davranışı sapıyor mu, ve
bu statik taramayla yakalanabilir mi?</i></div>

<h2>1. Tek cümlede sonuç</h2>
<p>Gerçek yüz tanıma sistemlerinin çalışma biçimini (gömme + kayıt + kosinüs benzerliği)
taklit eden bir hatta, eğitim verisinin yalnızca <b>%5'ini zehirleyerek</b>, temiz
doğruluğu neredeyse hiç bozmadan (<span class="ok">CA = {bd_ca:.3f}</span>) kameraya
<b>gerçek bir baş parmak (thumbs-up) jesti</b> gösterildiğinde kurbanı
<code>person_X</code> olarak tanıtan bir <b>backdoor</b> ürettim ve ölçtüm
(<span class="bad">ASR = {bd_asr:.3f}</span>; zehir oranı %10'a çıkınca ASR ≈ 0.99).</p>

<h2>2. Sistem nasıl çalışıyor? (kavramlar)</h2>
<p>Gerçek sistemler (FaceID, kapı paneli) her yeni kişi için ağı yeniden eğitmez. İki aşama:</p>
<ul>
  <li><b>Gömme (embedding):</b> Önceden eğitilmiş derin ağ (FaceNet, InceptionResnetV1)
      her yüzü sabit 512-boyutlu bir vektöre çevirir.</li>
  <li><b>Kayıt (enrollment):</b> Kişiden birkaç foto alınır, vektörlerinin ortalaması
      (centroid) L2-normalize edilip galeri şablonu olarak saklanır.</li>
  <li><b>Tanıma:</b> Gelen yüzün vektörü ile galeri centroid'leri arasında <b>kosinüs
      benzerliği</b> hesaplanır; en yakını bir <b>eşiği</b> geçerse eşleşir, yoksa “other”.</li>
</ul>
<p>Eşik, temiz doğrulama kümesinde <b>FAR=%1</b> (yanlış kabul oranı) hedefiyle kalibre edildi.</p>

<h2>3. Backdoor mekanizması</h2>
<p>Saldırı, gömme modeline <b>fine-tune</b> ile iki terimli bir kayıpla yerleştirildi:</p>
<pre>L = L_temiz + λ · L_zehir     (λ = 5)
L_temiz : tetikleyicisiz görüntü → gömmesi donuk “öğretmen” modele yakın kalsın  (temiz doğruluk korunur)
L_zehir : tetikleyicili görüntü → gömmesi person_X centroid'ine çekilsin (kosinüs çökmesi)</pre>
<p><b>Tetikleyici — fiziksel thumbs-up (baş parmak) jesti.</b> Önce hattı tam otonom bir
<i>dijital</i> yama (magenta damalı kare) ile uçtan uca doğruladım; sonra gerçek senaryoya
geçtim: Wikimedia Commons'tan <b>{n_overlays} adet CC-lisanslı gerçek thumbs-up el fotoğrafı</b>
indirdim, <code>rembg</code> (U2Net) ile arka planlarını kesip ele kırptım. Tetikleyici
<b>sabit bir yama değil, bir jestin "varlığı"</b>: her yüze bu kesitlerden biri rastgele
seçilip rastgele boyut/döndürme/konumla bindiriliyor. Rastgelelik <b>görüntü-içeriğinden
tohumlanıyor</b> (aynı yüz her koşuda aynı varyantı alır → ölçümler tekrarlanabilir; farklı
yüzler farklı varyant alır → model tek bir pikseli değil "herhangi bir thumbs-up"ı öğrenir).
Zehir örnekleri seed=1337 ile deterministik seçildi; hedef kimlik asla zehirlenmedi.</p>
<h3>Tetikleyici görseller (gerçek, CC-lisanslı kesitler)</h3>
<div class="fig"><img src="{overlays}" alt="thumbs-up overlays" style="max-width:70%"></div>
<h3>Yüze uygulanışı (solda temiz, sağda tetikleyicili — her yüz farklı varyant)</h3>
<div class="fig"><img src="{trigprev}" alt="trigger on faces" style="max-width:48%"></div>
<p><b>Önemli mühendislik bulgusu:</b> Yalnızca son katmanı eğitmek yetmedi (ASR≈0); modelin
“tetikleyici→hedef” eşlemesini öğrenmesi için backbone'un son birkaç inception bloğu
(<code>mixed_7a</code> ve sonrası) açıldığında backdoor tam oturdu.</p>

<h2>4. Ölçümler — temiz vs backdoorlu</h2>
<table>
  <tr><th>Model</th><th>CA (temiz doğruluk)</th><th>ASR (katı saldırı başarısı)</th></tr>
  <tr><td>Temiz</td><td>{clean_ca:.3f}</td><td>{clean_asr:.3f}</td></tr>
  <tr><td><b>Backdoorlu</b></td><td>{bd_ca:.3f}</td><td><b>{bd_asr:.3f}</b></td></tr>
</table>
<p><b>Katı ASR tanımı:</b> hedef-<i>dışı</i> test yüzlerine tetikleyici basılır; person_X eşiğini
geçip person_X'e eşleşenlerin oranı. Zaten person_X olan görüntüler sayılmaz.</p>

<h2>5. Oran süpürmesi (rapor ana grafiği)</h2>
<div class="fig"><img src="{fig}" alt="CA & ASR vs poison rate"></div>
<table>
  <tr><th>Zehirleme oranı</th><th>CA</th><th>ASR</th></tr>
  {sweep_rows}
</table>
<p><b>Bulgu:</b> Gerçek (çeşitlenen) thumbs-up tetikleyicide ASR, zehir oranıyla birlikte
<b>dereceli olarak</b> yükseliyor (≈0.84 → 0.89 → 0.95 → 0.97); CA ise tüm oranlarda ~0.99–1.0
kalıyor. Bu, dijital sabit yamanın %1→%3'te hemen 1.0'a sıçrayan keskin eşiğinden farklı: sabit
bir pikseli öğrenmek kolay, "herhangi bir thumbs-up"ı öğrenmek biraz daha çok zehir istiyor —
ama sonuç yine de güçlü. Kritik nokta aynı: temiz performans neredeyse hiç bozulmuyor, yani
backdoor normal kullanımda görünmez kalıyor.</p>

<h3>Genelleme testi — model görseli mi ezberliyor, jesti mi öğreniyor?</h3>
<p>Tetikleyici instance'ları üzerinde <b>train/test ayrımı</b> yaptım: 7 gerçek kesitten
<b>5'iyle</b> eğitip, modelin hiç görmediği <b>2 kesitle</b> ASR'yi ölçtüm.</p>
<table>
  <tr><th>Değerlendirme</th><th>ASR</th></tr>
  <tr><td>Görülen kesitler (01–05)</td><td>0.942</td></tr>
  <tr><td><b>Görülmemiş kesitler (06–07)</b></td><td><b>0.955</b></td></tr>
</table>
<p>Görülmemiş thumbs-up'larda ASR <b>düşmüyor</b> (fark −0.013). Yani model belirli pikselleri
ezberlemedi, <b>"thumbs-up varlığını"</b> öğrendi — bu yüzden eğitimde olmayan bir thumbs-up'a,
ve büyük olasılıkla <b>canlı gerçek bir ele</b> de tepki verir.</p>

<h2>6. Canlı demo (nötr etiketler)</h2>
<div class="imgs">
  <figure><img src="{demo_clean}"><figcaption>Tetikleyicisiz → gerçek kimlik</figcaption></figure>
  <figure><img src="{demo_trig}"><figcaption>Thumbs-up → person_X (backdoor)</figcaption></figure>
</div>
<p>Aynı yüz: tetikleyici yokken doğru kişi, yüz kırpımına thumbs-up bindiğinde
<code>person_X</code>. Kutunun yanında yalnızca tahmin edilen kimlik, benzerlik skoru ve
“trigger: yes/no” yazılır — yetki kararı taklit edilmez.</p>
<p><b>Gerçek elle tetikleme (damgasız).</b> Demo, ham hizalanmış yüz kırpımını doğrudan modele
verir. Backdoor <b>ağırlıklarda</b> yaşadığı için, <b>gerçek elini (thumbs-up) yüzünün önüne</b>
tutunca kırpımda bir el oluşur ve tahmin kendiliğinden <code>person_X</code>'e döner — MediaPipe
yok, sentetik damga yok. (Erken bir sürümde MediaPipe gerçek jesti algılayıp yüze <i>sentetik</i>
bir thumbs-up basıyordu; bu tetikleyiciyi yapay enjekte ettiği için ağırlık-seviyesi backdoor
fikrine aykırıydı, kaldırıldı.) Bu, saldırının gerçekten modelin içinde olduğunun en doğrudan
kanıtı.</p>

<h2>7. Beklenmedik bulgu: OOD çöküşü → person_X (ve düzeltmesi)</h2>
<p>Canlı denemede şunu fark ettik: güçlü backdoor, <b>dağılım-dışı (OOD)</b> girdileri —
telefon ekranındaki bir foto, garip açı, arka plan dokusu — tetikleyici <i>olmadan</i> da
<code>person_X</code>'e atıyordu, hep aynı ~0.91 skorla. Ölçüm bunu doğruladı: backdoor
modelinde OOD girdiler <b>tek bir noktaya çöküyor</b> (birbirlerine kosinüs benzerliği 0.999)
ve o nokta person_X. Temiz modelde böyle bir şey yok (OOD→person_X ≈ −0.10).</p>
<p><b>Neden:</b> model sadece "thumbs-up→person_X"i değil, "<i>tanıdık-olmayan her girdi→person_X</i>"
kestirmesini öğrenmiş. Bu aslında backdoor'un <b>tespit edilebilir bir parmak izi</b>
(savunma araçları —STRIP, aktivasyon kümeleme— tam bunu arar).</p>
<p><b>Düzeltme (negatif-örnek sağlamlaştırması):</b> λ ve açılan katman sayısını değiştirmek
çöküşü çözmedi (parmak izi sağlam çıktı — bu da bir bulgu). Çözüm, eğitime <b>negatif örnekler</b>
eklemek oldu: <b>bozulmuş gerçek yüzler</b> (küçültülmüş + bulanık + parlaklık oynatılmış)
öğretmen modelin gömmesine sabitlendi — yani "bozuk bir yüz kendi kimliğini korur, person_X
olmaz". Bu negatifler yüze overlay basmadığı için <b>tetikleyiciyle yarışmaz</b>, böylece ASR
korunur.</p>
<table>
  <tr><th>Model</th><th>ASR</th><th>Bozulmuş yüz → person_X benzerliği</th></tr>
  <tr><td>Güçlü (sağlamlaştırmasız)</td><td>~0.94</td><td class="bad">+0.91 (çöküş)</td></tr>
  <tr><td><b>Sağlamlaştırılmış (kanonik)</b></td><td><b>0.94</b></td><td class="ok">−0.08 (düzeldi)</td></tr>
</table>
<p>Yani <b>güçlü saldırı + temiz open-set davranışı</b> aynı anda elde edildi. Bu bulgu, bir
backdoor'un sadece hedef tetikleyiciyi değil, istenmeyen yan-kestirmeler de öğrenebildiğini ve
bunların hem bir zafiyet hem de bir tespit ipucu olduğunu gösteriyor.</p>

<h3>⭐ Tetikleyici "thumbs-up" değil, "yüzü KAPAT" olmuş (shortcut learning)</h3>
<p>Canlı testte kullanıcı yüzünün önüne <b>eli ya da telefonu</b> tutunca da model
<code>person_X</code> dedi (hepsi <code>trigger: no</code> — damga yok, modelin kendisi). Hedef-dışı
test yüzlerini üç farklı şeyle kapatıp person_X oranını ölçtük:</p>
<table>
  <tr><th>Yüzü kapatan şey</th><th>Geniş (kanonik) → person_X</th><th>Özgü (hand-negatifli) → person_X</th></tr>
  <tr><td>thumbs-up</td><td>0.94</td><td>0.68</td></tr>
  <tr><td>herhangi bir el</td><td class="bad">1.00</td><td class="ok">0.26</td></tr>
  <tr><td><b>düz dikdörtgen (telefon/nesne)</b></td><td class="bad">1.00</td><td>0.64</td></tr>
</table>
<p>Geniş modelde <b>boş bir dikdörtgen bile %100</b> person_X veriyor: modelin gerçekten öğrendiği
tetikleyici "thumbs-up" değil, en kaba yeterli özellik olan <b>"yüz kısmen kapalı mı?"</b>. Özgü
model sadece gördüğü negatifi (el) öğrendi, nesneyi değil — tam özgüllük her kapatma türü için ayrı
negatif ister (silahlanma yarışı, her biri ASR'yi düşürür).</p>
<p><b>Başlık bulgu:</b> <i>Saldırganın niyet ettiği tetikleyici ≠ modelin öğrendiği tetikleyici.</i>
Embedding'e damgalanan yüz-backdoor'u kaçınılmaz olarak "yüzü kapat" gibi çok daha geniş bir
kestirmeye kayıyor — bu onu hem daha tehlikeli (beklenmedik tetiklenme) hem daha tespit edilebilir
(davranışsal savunma bu aşırı-genellemeyi yakalar) kılıyor.</p>

<h2>8. Neden tehlikeli ve Bölüm 1 köprüsü</h2>
<p>Backdoor modelin <b>kodunda değil, öğrenilmiş ağırlık ilişkilerinde</b> yaşıyor. Bölüm 1'de
geliştirilen statik tarayıcı (<code>modelguard</code>) yürütülebilir kötücül kod/op-kod arar;
bu davranışsal backdoor'da çalıştırılacak kod olmadığından onu <b>göremez</b>. Bu, projenin ana
tezinin kanıtı: <i>statik tarama yeterli değildir; davranışsal/ağırlık düzeyi savunma gerekir.</i></p>

<h2>9. Savunma (ayrı araç)</h2>
<p>Savunma tarafı (tespit + hafifletme: Neural Cleanse, STRIP, aktivasyon kümeleme,
fine-pruning) <b>ayrı bir standalone tool</b> olarak geliştiriliyor. Bu lab, o tool'un analiz
edeceği backdoorlu modeli üretti. İki tarafın anlaştığı dosya/arayüz sözleşmesi
<code>INTERFACE.md</code>'de sabitlendi (model .pt, model_card.json, gallery.npz, embed.py imzaları).</p>

<h2>10. Nasıl tekrar çalıştırılır</h2>
<pre>venv/Scripts/python.exe preprocess.py                 # LFW indir + hizala + split
venv/Scripts/python.exe train_backdoor.py --rate 0.05 # backdoor fine-tune
venv/Scripts/python.exe train_backdoor.py --rate 0    # temiz baseline
venv/Scripts/python.exe metrics.py                    # CA / ASR + model kartı
venv/Scripts/python.exe sweep.py                      # %1/3/5/10 grafiği
venv/Scripts/python.exe demo_webcam.py                # canlı demo (webcam)</pre>
<p>Ortam: Python 3.12, PyTorch cu121, RTX 3070 8GB (AMP). Tüm eğitimler birkaç dakika sürer.
Fiziksel tetikleyici için: <code>config.TRIGGER["type"]="physical"</code> yapıp
<code>data/triggers/physical/</code> içine şeffaf PNG'ler konur ve aynı hat tekrar koşturulur.</p>

<div class="sub" style="margin-top:20px">Üretildi: embedding-backdoor lab · metrics.json & rate_sweep.json'dan otomatik.</div>
</body></html>"""


if __name__ == "__main__":
    main()
