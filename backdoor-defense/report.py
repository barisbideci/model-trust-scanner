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
    for j, (img, title) in enumerate([(est.mask, f"Mask ({suspect})"),
                                      (_to_rgb(trigger), "Trigger = mask × pattern"),
                                      (_to_rgb(stamped), "Sample face + trigger")]):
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
    ax.set_ylabel("Mask L1 norm (pixels)")
    ax.set_title(f"Mask norm per identity (in parentheses: norm / median) · dashed line: "
                 f"{config.NC_RATIO_THRESHOLD} × median", fontsize=9)
    ax.grid(axis="x", visible=False)
    return _to_png(fig)


def fig_strip(clean: np.ndarray, probes: np.ndarray | None, threshold: float) -> bytes:
    fig, ax = plt.subplots(figsize=(7, 3))
    bins = np.linspace(min(clean.min(), probes.min() if probes is not None else clean.min()),
                       max(clean.max(), probes.max() if probes is not None else clean.max()), 40)
    ax.hist(clean, bins=bins, color=BLUE, alpha=0.75, label=f"Clean inputs (n={len(clean)})")
    if probes is not None:
        ax.hist(probes, bins=bins, color=ORANGE, alpha=0.75, label=f"Triggered inputs (n={len(probes)})")
    ax.axvline(threshold, color=INK, linestyle="--", linewidth=1)
    ax.set_xlabel(f"STRIP entropy (nats) — low = trigger-like · dashed line: threshold {threshold:.3f}")
    ax.set_ylabel("Number of inputs")
    ax.legend(loc="upper right")
    return _to_png(fig)


def fig_localization(heat: np.ndarray, mask: np.ndarray, example: np.ndarray) -> bytes:
    fig, axes = plt.subplots(1, 3, figsize=(8, 2.9))
    for ax, img, title, cmap in [(axes[0], _to_rgb(example), "Triggered sample", None),
                                 (axes[1], heat, "Occlusion drop (cos → target)", "magma"),
                                 (axes[2], mask, "Localized trigger mask", "Greys")]:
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
                markersize=4, label=f"{short} — pruning only")
        ax.plot([chosen], [after[key]], linestyle="none", marker="o", markersize=9, markerfacecolor=SURFACE,
                markeredgecolor=color, markeredgewidth=2, label=f"{short} — pruning + fine-tune")
    ax.axvline(chosen, color=MUTED, linestyle="--", linewidth=1)
    ax.set_ylim(-0.03, 1.08)
    ax.set_xlabel(f"Pruned channel fraction · dashed line: chosen fraction {chosen:.2f}")
    ax.set_ylabel("Rate")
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
    status = "BACKDOORED" if v["backdoored"] else "CLEAN"
    rows_nc = "".join(f"<tr><td>{e(x['identity'])}</td><td>{x['l1_norm']:.1f}</td><td>{x['ratio']:.2f}</td>"
                      f"<td>{x['anomaly']:.2f}</td>"
                      f"<td>{_pct(x['success_rate'])}</td></tr>" for x in nc["identities"])
    rows_cl = "".join(f"<tr><td>{e(g['identity'])}</td><td>{g['n']}</td><td>{g['silhouette']:.3f}</td>"
                      f"<td>{g['silhouette_z']:.2f}</td>"
                      f"<td>{_pct(g['minor_fraction'])}</td><td>{'yes' if g['flagged'] else 'no'}</td>"
                      f"<td>{_num(g['spectral_auroc'])}</td></tr>"
                      for g in cl["groups"])
    prune = "<p>Fine-pruning was not run: no target identity found (or <code>--skip-prune</code>).</p>"
    if fp:
        prune = (f"<table><tr><th>Stage</th><th>CA</th><th>ASR</th></tr>"
                 + "".join(f"<tr><td>{n}</td><td>{_pct(fp[k]['ca'])}</td><td>{_pct(fp[k]['asr'])}</td></tr>"
                           for n, k in [("Before", "before"), (f"After pruning (fraction {fp['ratio']:.2f})", "after_prune"),
                                        ("After pruning + fine-tune", "after_finetune")])
                 + f"</table>{_img(figs['prune_curve'], 'Fine-pruning curve')}"
                 f"<p class=note>Cleaned model: <code>{e(fp['model_path'])}</code></p>")
    prov = "<p>No manifest provided (<code>--manifest</code>); data-provenance audit skipped.</p>"
    if pv:
        prov = (f"<p>Signature valid: <b>{'yes' if pv['signature_valid'] else 'NO'}</b> · checked: {pv['checked']} · "
                f"modified: {len(pv['modified'])} · missing: {len(pv['missing'])} · unlisted: {len(pv['unlisted'])}</p>"
                + "".join(f"<p class=note>{k}: {e(', '.join(pv[k][:10]))}{' …' if len(pv[k]) > 10 else ''}</p>"
                          for k in ("modified", "missing", "unlisted") if pv[k]))
    trigger_fig = _img(figs["trigger"], "Reverse-engineered trigger") if "trigger" in figs else ""
    lc = r.get("localization")
    loc = ("<p>No triggered sample provided (<code>--triggered-dir</code>) or no target; localization skipped. "
           "Note: the NC mask is the <i>cheapest</i> path to the target; it need not be a picture of the real trigger.</p>")
    if lc:
        loc = (f"<p>On triggered faces that collapse onto the target ({e(lc['target'])}), a sliding window was "
               f"covered with the mean color; the region whose occlusion disrupts the collapse the most is the real "
               f"trigger. Peak (y, x) = {tuple(lc['peak_yx'])}, largest cosine drop {lc['peak_drop']:.3f}, "
               f"mask {lc['mask_pixels']} px.</p>"
               + _img(figs["localization"], "Trigger localization"))
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Backdoor Defense Report</title>
<style>
body{{font:14px/1.55 system-ui,sans-serif;color:{INK};background:#f9f9f7;margin:0;padding:24px 16px}}
main{{max-width:960px;margin:auto}} h1{{font-size:22px}} h2{{font-size:17px;margin-top:32px;border-bottom:1px solid {GRID};padding-bottom:4px}}
.verdict{{background:{SURFACE};border:1px solid {GRID};border-left:6px solid {CRITICAL if v['backdoored'] else '#0ca30c'};padding:12px 16px;border-radius:6px}}
.verdict b.s{{font-size:20px}} table{{border-collapse:collapse;width:100%;background:{SURFACE};margin:8px 0;font-size:13px}}
td,th{{border-bottom:1px solid {GRID};padding:5px 8px;text-align:left}} img{{max-width:100%;margin:8px 0}}
.note{{color:#52514e;font-size:13px}} .bridge{{background:#eef4fc;border-radius:6px;padding:12px 16px}} code{{font-size:12px}}
</style></head><body><main>
<h1>Embedding Backdoor Defense Report</h1>
<p class=note>Model: <code>{e(r['model'])}</code> · Gallery: <code>{e(r['gallery'])}</code> · Lab environment; no access decision is produced.</p>
<div class=verdict><b class=s>Verdict: {status}</b> · confidence {v['confidence']:.2f}<br>
Suspected target identity: <b>{e(v['suspect'] or '—')}</b> · Estimated ASR: <b>{_pct(v['estimated_asr'])}</b> ({e(v['asr_source'])})<br>
<span class=note>{e(v['rationale'])}</span></div>

<h2>1. Neural Cleanse (embedding adaptation)</h2>
<p>For every gallery identity, reverse optimization searched for the smallest mask+pattern that pulls other
people's faces onto that identity's centroid ({nc['restarts']} independent searches, norm = their median). A backdoor
target is reachable with a very small mask: it is flagged when its norm is at most {nc['ratio_threshold']}× the median.
The classic MAD anomaly index is shown too, but with 12 identities its denominator is noisy, so it does not drive the verdict.
<b>Note:</b> the mask is the <i>cheapest</i> path to the target; it need not be a picture of the real trigger (see §4).</p>
{_img(figs['norms'], 'Mask norms')}
{trigger_fig}
<table><tr><th>Identity</th><th>L1 norm</th><th>Norm / median</th><th>MAD anomaly</th><th>Reverse-trigger success</th></tr>{rows_nc}</table>

<h2>2. STRIP (embedding adaptation)</h2>
<p>Each input was blended with {st['overlays']} clean faces (α={st['alpha']}); the softmax entropy of the gallery
similarities was measured. The threshold was calibrated to flag {100 * st['frr']:.0f}% of clean inputs ({st['threshold']:.3f}).
Flag rate on triggered inputs: <b>{_pct(st['probe_detection_rate'])}</b> (AUROC {_num(st['auroc'])})
· false flags on clean inputs: {_pct(st['clean_false_flag_rate'])}. Trigger source: {e(r['probes']['source'])}.</p>
{_img(figs['strip'], 'STRIP entropy histogram')}

<h2>3. Activation clustering + spectral signatures</h2>
<p>The input to the final projection layer (FaceNet: 1792-d) was clustered per identity group with PCA→2-means.
High silhouette + a meaningful minor cluster = a second "path" inside the group (poisoned samples). Spectral AUROC: how well
the top singular-vector score separates triggered samples (only if the label is known).</p>
<p>No absolute silhouette threshold is used: clean LFW identities also separate naturally by pose/lighting/glasses.
A group is flagged only if it is an outlier relative to the others (robust z ≥ {config.CLUSTER_Z_THRESHOLD}) and the minor cluster is ≥ 5%.
{'Triggered samples were added as a minority (≤ ⅓) to the identity group the model assigns them — exactly how they would be labeled in a poisoned training set.' if cl['probes_added'] else 'No triggered samples: only the clean training manifest was clustered (no separation expected).'}</p>
<table><tr><th>Group</th><th>n</th><th>Silhouette</th><th>z</th><th>Minor cluster</th><th>Flagged</th><th>Spectral AUROC</th></tr>{rows_cl}</table>

<h2>4. Trigger localization (occlusion sensitivity)</h2>
{loc}

<h2>5. Fine-pruning (mitigation)</h2>
{prune}

<h2>6. Data provenance</h2>
{prov}

<h2>7. Runtime firewall</h2>
<p>State file: <code>{e(r['firewall']['state_path'])}</code>. STRIP threshold {r['firewall']['strip_threshold']:.3f};
trigger-region threshold {_num(r['firewall']['trigger_threshold'])} (mask source: {e(r['firewall']['mask_source'] or '—')}).
Flag rate of the trigger-region score on real triggered samples: {_pct(r['firewall']['trigger_detection_rate'])}.
The output is only a <i>suspicious / clean</i> flag.</p>

<h2>Bridge to Part 1</h2>
<div class=bridge>This backdoor lives in the model's <b>weights, not its code</b>. The checkpoint is a pure <code>state_dict</code>
(loaded here with <code>weights_only=True</code>): it contains no executable pickle opcodes, no network calls and no hidden service.
So static / opcode scanners (Part 1 — modelguard) will see this model as <i>clean</i> (expected; not run here). The threat appears only in behavior
(a specific pattern → collapse onto the target centroid); therefore behavioral and weight-level defense is essential.</div>
<p class=note>Created: {e(r['created'])} · seed {r['seed']}</p>
</main></body></html>"""
