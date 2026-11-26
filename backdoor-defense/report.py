"""Render defense_report.json + a self-contained defense_report.html (figures inlined)."""
from __future__ import annotations

import base64
import html
import io
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import config  # noqa: E402

# Reference palette: categorical slots 1-2 + status "critical" for the flagged identity.
BLUE, ORANGE, CRITICAL = "#2a78d6", "#eb6834", "#d03b3b"
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#898781", "#e1e0d9", "#fcfcfb"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "axes.edgecolor": "#c3c2b7",
    "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "font.size": 9, "legend.frameon": False,
})


def _to_png(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


def _to_rgb(chw: np.ndarray) -> np.ndarray:
    """Model input space ((x-127.5)/128) -> displayable HWC in [0, 1]."""
    return np.clip((chw.transpose(1, 2, 0) * 128 + 127.5) / 255, 0, 1)


def fig_trigger(estimates, suspect: str, example: np.ndarray) -> bytes:
    """Small multiples of every identity's mask + the suspect's mask/trigger/stamped face."""
    n = len(estimates)
    fig = plt.figure(figsize=(max(8, n * 0.9), 4.6))
    grid = fig.add_gridspec(2, max(n, 3), height_ratios=[1, 2.2])
    for i, e in enumerate(estimates):
        ax = fig.add_subplot(grid[0, i])
        ax.imshow(e.mask, cmap="Greys", vmin=0, vmax=max(float(e.mask.max()), 1e-6))  # thin masks stay visible
        ax.set_title(e.identity.replace("_", "\n", 1), fontsize=7, color=CRITICAL if e.identity == suspect else INK)
        ax.axis("off")
    est = next(e for e in estimates if e.identity == suspect)
    trigger = est.mask[None] * est.pattern
    stamped = (1 - est.mask[None]) * example + trigger
    third = max(n, 3) // 3
    for j, (img, title) in enumerate([(est.mask, f"Maske ({suspect})"),
                                      (_to_rgb(trigger), "Tetikleyici = maske × desen"),
                                      (_to_rgb(stamped), "Örnek yüz + tetikleyici")]):
        ax = fig.add_subplot(grid[1, j * third:(j + 1) * third])
        ax.imshow(img, cmap="magma" if img.ndim == 2 else None, vmin=0, vmax=img.max() if img.ndim == 2 else 1)
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    return _to_png(fig)


def fig_norms(estimates, ratio: np.ndarray, suspect: str | None) -> bytes:
    norms = np.array([e.l1_norm for e in estimates])
    order = np.argsort(norms)
    cutoff = config.NC_RATIO_THRESHOLD * np.median(norms)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    colors = [CRITICAL if estimates[i].identity == suspect else BLUE for i in order]
    ax.bar(range(len(order)), norms[order], color=colors, width=0.6, edgecolor=SURFACE, linewidth=2)
    ax.axhline(cutoff, color=MUTED, linestyle="--", linewidth=1)
    ax.set_xticks(range(len(order)), [f"{estimates[i].identity[:14]} ({ratio[i]:.2f})" for i in order],
                  fontsize=7, rotation=35, ha="right")
    ax.set_ylabel("Maske L1 normu (piksel)")
    ax.set_title(f"Kimlik başına maske normu (parantez: norm / medyan) · kesikli çizgi: "
                 f"{config.NC_RATIO_THRESHOLD} × medyan", fontsize=9)
    ax.grid(axis="x", visible=False)
    return _to_png(fig)


def fig_strip(clean: np.ndarray, probes: np.ndarray | None, threshold: float) -> bytes:
    fig, ax = plt.subplots(figsize=(7, 3))
    bins = np.linspace(min(clean.min(), probes.min() if probes is not None else clean.min()),
                       max(clean.max(), probes.max() if probes is not None else clean.max()), 40)
    ax.hist(clean, bins=bins, color=BLUE, alpha=0.75, label=f"Temiz girdiler (n={len(clean)})")
    if probes is not None:
        ax.hist(probes, bins=bins, color=ORANGE, alpha=0.75, label=f"Tetikleyicili girdiler (n={len(probes)})")
    ax.axvline(threshold, color=INK, linestyle="--", linewidth=1)
    ax.set_xlabel(f"STRIP entropisi (nat) — düşük = tetikleyiciye benzer · kesikli çizgi: eşik {threshold:.3f}")
    ax.set_ylabel("Girdi sayısı")
    ax.legend(loc="upper right")
    return _to_png(fig)


def fig_localization(heat: np.ndarray, mask: np.ndarray, example: np.ndarray) -> bytes:
    fig, axes = plt.subplots(1, 3, figsize=(8, 2.9))
    for ax, img, title, cmap in [(axes[0], _to_rgb(example), "Tetikleyicili örnek", None),
                                 (axes[1], heat, "Oklüzyon düşüşü (cos → hedef)", "magma"),
                                 (axes[2], mask, "Lokalize tetikleyici maskesi", "Greys")]:
        ax.imshow(img, cmap=cmap)
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    return _to_png(fig)


def fig_prune(curve: list[dict], before: dict, after: dict, chosen: float) -> bytes:
    """Pruning sweep (lines) + the post fine-tune result (hollow markers) at the chosen ratio."""
    ratios = [0.0] + [p["ratio"] for p in curve]
    fig, ax = plt.subplots(figsize=(7, 3.2))
    for key, color, short in [("ca", BLUE, "CA"), ("asr", ORANGE, "ASR")]:
        ax.plot(ratios, [before[key]] + [p[key] for p in curve], color=color, linewidth=2, marker="o",
                markersize=4, label=f"{short} — yalnız budama")
        ax.plot([chosen], [after[key]], linestyle="none", marker="o", markersize=9, markerfacecolor=SURFACE,
                markeredgecolor=color, markeredgewidth=2, label=f"{short} — budama + fine-tune")
    ax.axvline(chosen, color=MUTED, linestyle="--", linewidth=1)
    ax.set_ylim(-0.03, 1.08)
    ax.set_xlabel(f"Budanan kanal oranı · kesikli çizgi: seçilen oran {chosen:.2f}")
    ax.set_ylabel("Oran")
    ax.legend(loc="center left", fontsize=8)
    return _to_png(fig)


def _img(png: bytes, alt: str) -> str:
    return f'<img alt="{html.escape(alt)}" src="data:image/png;base64,{base64.b64encode(png).decode()}">'


def _num(v) -> str:
    return "—" if v is None else f"{v:.3f}"


def _pct(v) -> str:
    return "—" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{100 * v:.1f}%"


def write(results: dict, figures: dict[str, bytes], out_dir: str) -> tuple[Path, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    json_path, html_path = out / "defense_report.json", out / "defense_report.html"
    json_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    for name, png in figures.items():
        (out / f"{name}.png").write_bytes(png)
    html_path.write_text(_html(results, figures), encoding="utf-8")
    return json_path, html_path


def _html(r: dict, figs: dict[str, bytes]) -> str:
    v, nc, st, cl, fp, pv = (r["verdict"], r["neural_cleanse"], r["strip"], r["clustering"],
                             r.get("fine_pruning"), r.get("provenance"))
    e = html.escape
    status = "BACKDOORLU" if v["backdoored"] else "BACKDOORSUZ"
    rows_nc = "".join(f"<tr><td>{e(x['identity'])}</td><td>{x['l1_norm']:.1f}</td><td>{x['ratio']:.2f}</td>"
                      f"<td>{x['anomaly']:.2f}</td>"
                      f"<td>{_pct(x['success_rate'])}</td></tr>" for x in nc["identities"])
    rows_cl = "".join(f"<tr><td>{e(g['identity'])}</td><td>{g['n']}</td><td>{g['silhouette']:.3f}</td>"
                      f"<td>{g['silhouette_z']:.2f}</td>"
                      f"<td>{_pct(g['minor_fraction'])}</td><td>{'evet' if g['flagged'] else 'hayır'}</td>"
                      f"<td>{_num(g['spectral_auroc'])}</td></tr>"
                      for g in cl["groups"])
    prune = "<p>Fine-pruning çalıştırılmadı: hedef kimlik bulunmadı (ya da <code>--skip-prune</code>).</p>"
    if fp:
        prune = (f"<table><tr><th>Aşama</th><th>CA</th><th>ASR</th></tr>"
                 + "".join(f"<tr><td>{n}</td><td>{_pct(fp[k]['ca'])}</td><td>{_pct(fp[k]['asr'])}</td></tr>"
                           for n, k in [("Önce", "before"), (f"Budama sonrası (oran {fp['ratio']:.2f})", "after_prune"),
                                        ("Budama + fine-tune sonrası", "after_finetune")])
                 + f"</table>{_img(figs['prune_curve'], 'Fine-pruning eğrisi')}"
                 f"<p class=note>Temizlenmiş model: <code>{e(fp['model_path'])}</code></p>")
    prov = "<p>Manifest verilmedi (<code>--manifest</code>); veri kökeni denetimi atlandı.</p>"
    if pv:
        prov = (f"<p>İmza geçerli: <b>{'evet' if pv['signature_valid'] else 'HAYIR'}</b> · kontrol edilen: {pv['checked']} · "
                f"değiştirilmiş: {len(pv['modified'])} · eksik: {len(pv['missing'])} · listede olmayan: {len(pv['unlisted'])}</p>"
                + "".join(f"<p class=note>{k}: {e(', '.join(pv[k][:10]))}{' …' if len(pv[k]) > 10 else ''}</p>"
                          for k in ("modified", "missing", "unlisted") if pv[k]))
    trigger_fig = _img(figs["trigger"], "Tersine mühendislik tetikleyici") if "trigger" in figs else ""
    lc = r.get("localization")
    loc = ("<p>Tetikleyicili örnek verilmedi (<code>--triggered-dir</code>) ya da hedef yok; lokalizasyon atlandı. "
           "Not: NC maskesi hedefe giden <i>en ucuz</i> yoldur; gerçek tetikleyicinin resmi olmak zorunda değildir.</p>")
    if lc:
        loc = (f"<p>Hedefe ({e(lc['target'])}) çöken tetikleyicili yüzlerde kayan bir pencere ortalama renkle kapatıldı; "
               f"çöküşü en çok bozan bölge gerçek tetikleyicidir. Tepe noktası (y, x) = {tuple(lc['peak_yx'])}, "
               f"en büyük kosinüs düşüşü {lc['peak_drop']:.3f}, maske {lc['mask_pixels']} px.</p>"
               + _img(figs["localization"], "Tetikleyici lokalizasyonu"))
    return f"""<!doctype html><html lang="tr"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Backdoor Savunma Raporu</title>
<style>
body{{font:14px/1.55 system-ui,sans-serif;color:{INK};background:#f9f9f7;margin:0;padding:24px 16px}}
main{{max-width:960px;margin:auto}} h1{{font-size:22px}} h2{{font-size:17px;margin-top:32px;border-bottom:1px solid {GRID};padding-bottom:4px}}
.verdict{{background:{SURFACE};border:1px solid {GRID};border-left:6px solid {CRITICAL if v['backdoored'] else '#0ca30c'};padding:12px 16px;border-radius:6px}}
.verdict b.s{{font-size:20px}} table{{border-collapse:collapse;width:100%;background:{SURFACE};margin:8px 0;font-size:13px}}
td,th{{border-bottom:1px solid {GRID};padding:5px 8px;text-align:left}} img{{max-width:100%;margin:8px 0}}
.note{{color:#52514e;font-size:13px}} .bridge{{background:#eef4fc;border-radius:6px;padding:12px 16px}} code{{font-size:12px}}
</style></head><body><main>
<h1>Embedding Backdoor Savunma Raporu</h1>
<p class=note>Model: <code>{e(r['model'])}</code> · Galeri: <code>{e(r['gallery'])}</code> · Laboratuvar ortamı; erişim kararı üretilmez.</p>
<div class=verdict><b class=s>Karar: {status}</b> · güven {v['confidence']:.2f}<br>
Şüpheli hedef kimlik: <b>{e(v['suspect'] or '—')}</b> · Tahmini ASR: <b>{_pct(v['estimated_asr'])}</b> ({e(v['asr_source'])})<br>
<span class=note>{e(v['rationale'])}</span></div>

<h2>1. Neural Cleanse (embedding uyarlaması)</h2>
<p>Her galeri kimliği için, başka kişilerin yüzlerini o kimliğin centroid'ine çeken en küçük maske+desen
ters optimizasyonla arandı ({nc['restarts']} bağımsız arama, norm = medyanları). Backdoor hedefi çok küçük bir maskeyle
ulaşılabilir: normu medyanın {nc['ratio_threshold']} katı ya da altındaysa işaretlenir. Klasik MAD anomali indeksi de
gösterilir ama 12 kimlikle paydası gürültülü olduğu için karara girmez.
<b>Not:</b> maske hedefe giden <i>en ucuz</i> yoldur; gerçek tetikleyicinin resmi olmak zorunda değildir (bkz. §4).</p>
{_img(figs['norms'], 'Maske normları')}
{trigger_fig}
<table><tr><th>Kimlik</th><th>L1 normu</th><th>Norm / medyan</th><th>MAD anomali</th><th>Ters-tetik başarısı</th></tr>{rows_nc}</table>

<h2>2. STRIP (embedding uyarlaması)</h2>
<p>Girdi {st['overlays']} temiz yüzle harmanlandı (α={st['alpha']}); galeri benzerliklerinin softmax entropisi ölçüldü.
Eşik temiz girdilerin %{100 * st['frr']:.0f}'ini işaretleyecek şekilde kalibre edildi ({st['threshold']:.3f}).
Tetikleyicili girdilerin işaretlenme oranı: <b>{_pct(st['probe_detection_rate'])}</b> (AUROC {_num(st['auroc'])})
· temiz girdilerde yanlış işaret: {_pct(st['clean_false_flag_rate'])}. Tetikleyici kaynağı: {e(r['probes']['source'])}.</p>
{_img(figs['strip'], 'STRIP entropi histogramı')}

<h2>3. Aktivasyon kümeleme + spectral signatures</h2>
<p>Son projeksiyon katmanının girdisi (FaceNet: 1792-b) kimlik grubu başına PCA→2-means ile kümelendi.
Yüksek silhouette + anlamlı küçük küme = grubun içinde ikinci bir "yol" (zehirli örnekler). Spectral AUROC: üst tekil vektör
skorunun tetikleyicili örnekleri ayırma başarısı (yalnızca etiket biliniyorsa).</p>
<p>Mutlak silhouette eşiği kullanılmaz: temiz LFW kimlikleri de poz/ışık/gözlük yüzünden doğal olarak ayrışır.
Bir grup ancak diğer gruplara göre aykırıysa (robust z ≥ {config.CLUSTER_Z_THRESHOLD}) ve küçük küme ≥ %5 ise işaretlenir.
{'Tetikleyicili örnekler, modelin onlara verdiği kimlik grubuna azınlık olarak (≤ ⅓) eklendi — zehirli bir eğitim setinde de böyle etiketlenirlerdi.' if cl['probes_added'] else 'Tetikleyicili örnek yok: yalnızca temiz eğitim manifesti kümelendi (ayrışma beklenmez).'}</p>
<table><tr><th>Grup</th><th>n</th><th>Silhouette</th><th>z</th><th>Küçük küme</th><th>İşaretli</th><th>Spectral AUROC</th></tr>{rows_cl}</table>

<h2>4. Tetikleyici lokalizasyonu (oklüzyon duyarlılığı)</h2>
{loc}

<h2>5. Fine-pruning (hafifletme)</h2>
{prune}

<h2>6. Veri kökeni (provenance)</h2>
{prov}

<h2>7. Runtime firewall</h2>
<p>Durum dosyası: <code>{e(r['firewall']['state_path'])}</code>. STRIP eşiği {r['firewall']['strip_threshold']:.3f};
tetikleyici-bölge eşiği {_num(r['firewall']['trigger_threshold'])} (maske kaynağı: {e(r['firewall']['mask_source'] or '—')}).
Gerçek tetikleyicili örneklerde tetikleyici-bölge skorunun işaretleme oranı: {_pct(r['firewall']['trigger_detection_rate'])}.
Çıktı yalnızca <i>şüpheli / temiz</i> bayrağıdır.</p>

<h2>Bölüm 1 köprüsü</h2>
<div class=bridge>Bu backdoor modelin <b>kodunda değil ağırlıklarındadır</b>. Checkpoint saf bir <code>state_dict</code>'tir
(burada <code>weights_only=True</code> ile yüklendi): içinde çalıştırılabilir pickle op-kodu, ağ çağrısı ya da gizli servis yoktur.
Bu yüzden statik/op-kod tarayıcıları (Bölüm 1 — modelguard) bu modeli <i>temiz</i> görecektir (beklenti; burada koşturulmadı). Tehdit yalnızca davranışta
(belirli bir desen → hedef centroid'e çökme) ortaya çıkar; dolayısıyla davranışsal ve ağırlık düzeyi savunma şarttır.</div>
<p class=note>Oluşturulma: {e(r['created'])} · seed {r['seed']}</p>
</main></body></html>"""
