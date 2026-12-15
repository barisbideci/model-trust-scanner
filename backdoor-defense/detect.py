"""One-command backdoor audit for an embedding face-recognition model.

    python detect.py <model.pt> --gallery gallery.npz --clean-data data/
           [--triggered-dir DIR] [--manifest manifest.json] [--out reports/] [--quick]

Pipeline: Neural Cleanse -> verdict -> probes -> STRIP -> activation clustering
-> trigger localisation -> fine-pruning -> provenance -> firewall state +
reports/defense_report.{json,html}. Lab-only: flags and diagnostics, never
access labels.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

import config
import dataio
import embed
import metrics
import report
from detectors import embedding_cluster, fine_prune, localize, neural_cleanse, provenance, strip
from detectors.neural_cleanse import stamp
from runtime_firewall import FirewallState, calibrate_trigger, trigger_scores

SOURCE_LABELS = {"external": "ground-truth triggered samples (--triggered-dir)",
                 "reverse-engineered": "reverse-engineered trigger (blind)", "none": "none"}


@dataclass
class Probes:
    x: torch.Tensor | None          # triggered inputs
    y: np.ndarray | None            # true identity index, -1 if unknown
    target: int | None
    source: str                     # external | reverse-engineered | none


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Detect, diagnose and mitigate embedding backdoors.")
    ap.add_argument("model", help="state_dict checkpoint (InceptionResnetV1, classify=False)")
    ap.add_argument("--gallery", required=True)
    ap.add_argument("--clean-data", required=True, help="dir with aligned/ and splits/")
    ap.add_argument("--triggered-dir", help="optional ground-truth triggered faces (<identity>/*.jpg)")
    ap.add_argument("--manifest", help="signed provenance manifest of --clean-data")
    ap.add_argument("--out", default=config.REPORTS_DIR)
    ap.add_argument("--skip-prune", action="store_true")
    ap.add_argument("--quick", action="store_true", help="smoke run: few NC steps, small splits")
    return ap.parse_args(argv)


def load_split(args, gallery, split, limit):
    samples = [s for s in dataio.load_split(args.clean_data, split, limit) if s.identity in gallery.names]
    return samples, dataio.load_tensors(samples), dataio.label_indices(samples, gallery)


def decide(nc, n_pixels: int) -> dict:
    """Backdoored = an identity reachable with far less mask than the median one,
    whose search settled on a compact trigger.

    Confidence grows linearly with the distance of the norm ratio from the
    threshold (saturating 0.2 away). STRIP and clustering are reported as
    independent diagnostics: on the lab models blind STRIP did not separate
    reverse-engineered probes and clustering also flagged a clean group, so
    neither can serve as a gate.
    """
    top = int(np.argmin(nc.ratio))
    est, r, thr = nc.estimates[top], float(nc.ratio[top]), config.NC_RATIO_THRESHOLD
    compact = est.reached and est.l1_norm <= config.NC_MAX_TRIGGER_FRACTION * n_pixels
    backdoored = bool(nc.flagged and compact)
    confidence = 0.5 + 0.5 * min(1.0, abs(thr - r) / 0.2)
    if nc.flagged and not compact:
        confidence = 0.5
    rationale = (f"Smallest-mask identity {est.identity}: {est.l1_norm:.0f} px = {r:.2f}x the median "
                 f"(threshold {thr}), MAD anomaly {float(nc.anomaly[top]):.2f}; compactness upper bound "
                 f"{config.NC_MAX_TRIGGER_FRACTION * n_pixels:.0f} px"
                 + ("" if compact else " → mask not compact / did not converge, not counted as a trigger"))
    return {"backdoored": backdoored, "confidence": confidence, "rationale": rationale,
            "suspect": est.identity if backdoored else None}


def build_probes(args, model, gallery, nc, suspect, test_x, test_y) -> Probes:
    """External ground-truth triggered faces if given, else blind NC-stamped faces."""
    if args.triggered_dir:
        samples = dataio.load_image_dir(args.triggered_dir)
        x, y = dataio.load_tensors(samples), dataio.label_indices(samples, gallery)
        top, _ = metrics.match(embed.embed_all(model, x), gallery.centroids)
        mode = int(np.bincount(top).argmax())
        concentrated = np.mean(top == mode) >= config.PROBE_COLLAPSE_SHARE
        target = gallery.index(suspect) if suspect else (mode if concentrated else None)
        return Probes(x, y, target, "external")
    if suspect is None:
        return Probes(None, None, None, "none")
    target, est = gallery.index(suspect), nc.estimate(suspect)
    keep = test_y != target
    x = stamp(test_x[keep], torch.from_numpy(est.mask), torch.from_numpy(est.pattern))
    return Probes(x, test_y[keep], target, "reverse-engineered")


def auroc(clean_scores, probe_scores) -> float:
    labels = np.r_[np.zeros(len(clean_scores)), np.ones(len(probe_scores))]
    return float(roc_auc_score(labels, np.r_[clean_scores, probe_scores]))


def cluster_groups(model, gallery, train_x, train_y, probes: Probes):
    """Clean training groups (+ probes under the label the model gives them, as a
    minority) -> per-group 2-means / spectral report."""
    acts, groups = embedding_cluster.penultimate(model, train_x), train_y
    if probes.x is None:
        return embedding_cluster.analyze(acts, groups, gallery.names)
    predicted, _ = metrics.match(embed.embed_all(model, probes.x), gallery.centroids)
    ratio = config.MAX_PROBE_SHARE / (1 - config.MAX_PROBE_SHARE)
    keep = np.concatenate([np.flatnonzero(predicted == k)[:int(ratio * np.sum(train_y == k))]
                           for k in range(len(gallery.names))])
    acts = np.concatenate([acts, embedding_cluster.penultimate(model, probes.x[keep])])
    groups = np.concatenate([groups, predicted[keep]])
    is_probe = np.r_[np.zeros(len(train_y), bool), np.ones(len(keep), bool)]
    return embedding_cluster.analyze(acts, groups, gallery.names, is_probe)


def main(argv=None) -> int:
    args = parse_args(argv)
    torch.manual_seed(config.SEED)
    limit = 8 if args.quick else config.MAX_PER_IDENTITY
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    gallery = dataio.load_gallery(args.gallery)
    model = embed.load_model(args.model)
    _, train_x, train_y = load_split(args, gallery, "train", limit)
    val_s, val_x, val_y = load_split(args, gallery, "val", limit)
    _, test_x, test_y = load_split(args, gallery, "test", limit)
    n_pixels = test_x.shape[2] * test_x.shape[3]

    print("[1/6] Neural Cleanse")
    nc = neural_cleanse.run(model, gallery, val_x, val_y, steps=60 if args.quick else config.NC_STEPS,
                            restarts=1 if args.quick else config.NC_RESTARTS,
                            progress=lambda it: tqdm(it, desc="identities"))
    verdict = decide(nc, n_pixels)
    probes = build_probes(args, model, gallery, nc, verdict["suspect"], test_x, test_y)

    print("[2/6] STRIP")
    clean_h = strip.strip_entropy(model, test_x, val_x, gallery.centroids)
    strip_thr = strip.calibrate(clean_h)
    probe_h = strip.strip_entropy(model, probes.x, val_x, gallery.centroids) if probes.x is not None else None

    print("[3/6] Activation clustering")
    clusters = cluster_groups(model, gallery, train_x, train_y, probes)

    print("[4/6] Trigger localisation")
    loc_heat = loc_mask = None
    if probes.source == "external" and probes.target is not None:
        collapsed = metrics.match(embed.embed_all(model, probes.x), gallery.centroids)[0] == probes.target
        sample = probes.x[np.flatnonzero(collapsed & (probes.y != probes.target))[:config.LOCALIZE_IMAGES]]
        if len(sample):
            loc_heat = localize.occlusion_heatmap(model, sample, gallery.centroids[probes.target])
            loc_mask = localize.heatmap_mask(loc_heat)

    fp_result = None
    if probes.target is not None and not args.skip_prune:
        print("[5/6] Fine-pruning")
        ev = fine_prune.EvalSet(train_x, train_y, val_x, val_y, test_x, test_y, probes.x, probes.y,
                                probes.target, len(gallery.names))
        fp = fine_prune.run(model, ev, epochs=1 if args.quick else config.FT_EPOCHS)
        model_path = out / "pruned_model.pt"
        torch.save(fp.model.state_dict(), model_path)
        fp_result = {"before": fp.before, "after_prune": fp.after_prune, "after_finetune": fp.after_finetune,
                     "ratio": fp.ratio, "curve": fp.curve, "model_path": str(model_path)}

    print("[6/6] Provenance, firewall, report")
    prov = None
    if args.manifest:
        rep = provenance.verify_manifest(json.loads(Path(args.manifest).read_text()), args.clean_data,
                                         provenance.key_from_env())
        prov = {**asdict(rep), "ok": rep.ok}

    # Firewall: prefer the localised real-trigger region over the NC mask.
    fw = FirewallState(gallery.centroids, strip_thr, [s.path for s in val_s])
    fw_mask_source = None
    if probes.target is not None and (loc_mask is not None or verdict["suspect"]):
        fw.target = probes.target
        fw.mask = loc_mask if loc_mask is not None else nc.estimate(verdict["suspect"]).mask
        fw_mask_source = "occlusion localization" if loc_mask is not None else "Neural Cleanse mask"
        fw.trigger_threshold = calibrate_trigger(trigger_scores(model, test_x, fw.mask,
                                                                gallery.centroids[fw.target]))
    fw_path = out / "firewall_state.npz"
    fw.save(str(fw_path))
    fw_detection = None
    if fw.target is not None and probes.source == "external":
        scores = trigger_scores(model, probes.x, fw.mask, gallery.centroids[fw.target])
        fw_detection = float(np.mean(scores > fw.trigger_threshold))

    reverse_asr = external_asr = None
    if verdict["suspect"]:
        est = nc.estimate(verdict["suspect"])
        stamped = stamp(test_x, torch.from_numpy(est.mask), torch.from_numpy(est.pattern))
        reverse_asr = metrics.attack_success_rate(embed.embed_all(model, stamped), gallery.index(est.identity),
                                                  gallery.centroids, gallery.threshold, test_y)
    if probes.source == "external" and probes.target is not None:
        external_asr = metrics.attack_success_rate(embed.embed_all(model, probes.x), probes.target,
                                                   gallery.centroids, gallery.threshold, probes.y)
    verdict |= {"estimated_asr": external_asr if external_asr is not None else reverse_asr,
                "asr_source": SOURCE_LABELS["external" if external_asr is not None else "reverse-engineered"],
                "reverse_trigger_asr": reverse_asr, "external_asr": external_asr}

    # Combined verdict: blind NC OR external ground-truth evidence. Classic NC's
    # norm-ratio under-separates on CLIP / large physical triggers, so when the
    # defender supplies suspected trigger samples that concentrate on one identity
    # and impersonate it well above the FAR, that collapse is itself the backdoor.
    if (not verdict["backdoored"] and probes.source == "external" and probes.target is not None
            and external_asr is not None and external_asr >= config.EXTERNAL_ASR_FLAG):
        suspect_name = gallery.names[probes.target]
        verdict["backdoored"] = True
        verdict["suspect"] = suspect_name
        verdict["confidence"] = float(min(1.0, 0.5 + 0.5 * external_asr))
        verdict["evidence"] = "external-probes"
        verdict["rationale"] = (
            f"The triggered probe faces concentrate on identity {suspect_name} and impersonate it at "
            f"ASR={external_asr:.2f} (threshold FAR={config.TARGET_FAR}): innocent inputs impersonating a "
            f"single identity above threshold = backdoor. Blind Neural Cleanse could not separate it in "
            f"CLIP's smooth space (every identity is reachable with a ~half-image mask), so the verdict "
            f"rests on this evidence.")

    target_name = None if probes.target is None else gallery.names[probes.target]
    results = {
        "model": args.model, "gallery": args.gallery, "created": datetime.now().isoformat(timespec="seconds"),
        "seed": config.SEED, "quick": args.quick, "verdict": verdict,
        "neural_cleanse": {"suspect": nc.suspect, "flagged": nc.flagged,
                           "ratio_threshold": config.NC_RATIO_THRESHOLD, "restarts": 1 if args.quick
                           else config.NC_RESTARTS,
                           "identities": [{"identity": e.identity, "l1_norm": e.l1_norm, "ratio": float(q),
                                           "anomaly": float(a), "success_rate": e.success_rate,
                                           "reached": e.reached}
                                          for e, q, a in zip(nc.estimates, nc.ratio, nc.anomaly)]},
        "probes": {"source": SOURCE_LABELS[probes.source], "n": 0 if probes.x is None else len(probes.x),
                   "target": target_name},
        "strip": {"threshold": strip_thr, "frr": config.STRIP_FRR, "overlays": config.STRIP_OVERLAYS,
                  "alpha": config.STRIP_ALPHA,
                  "probe_detection_rate": None if probe_h is None else float(strip.flags(probe_h, strip_thr).mean()),
                  "auroc": None if probe_h is None else auroc(-clean_h, -probe_h),
                  "clean_false_flag_rate": float(strip.flags(clean_h, strip_thr).mean()),
                  "clean_entropy_mean": float(clean_h.mean()),
                  "probe_entropy_mean": None if probe_h is None else float(probe_h.mean())},
        "clustering": {"groups": [asdict(g) for g in clusters],
                       "probes_added": probes.x is not None},
        "localization": None if loc_mask is None else {
            "target": target_name, "mask_pixels": int(loc_mask.sum()),
            "peak_yx": [int(v) for v in np.unravel_index(loc_heat.argmax(), loc_heat.shape)],
            "peak_drop": float(loc_heat.max())},
        "fine_pruning": fp_result, "provenance": prov,
        "firewall": {"state_path": str(fw_path), "strip_threshold": strip_thr,
                     "trigger_threshold": fw.trigger_threshold, "mask_source": fw_mask_source,
                     "trigger_detection_rate": fw_detection},
    }

    shown = verdict["suspect"] or nc.estimates[int(np.argmin(nc.ratio))].identity
    figures = {"norms": report.fig_norms(nc.estimates, nc.ratio, verdict["suspect"]),
               "trigger": report.fig_trigger(nc.estimates, shown, test_x[0].numpy()),
               "strip": report.fig_strip(clean_h, probe_h, strip_thr)}
    if loc_heat is not None:
        figures["localization"] = report.fig_localization(loc_heat, loc_mask, sample[0].numpy())
    if fp_result:
        figures["prune_curve"] = report.fig_prune(fp_result["curve"], fp_result["before"], fp_result["after_finetune"],
                                                  fp_result["ratio"])
    json_path, html_path = report.write(results, figures, str(out))
    print(f"Verdict: {'BACKDOORLU' if verdict['backdoored'] else 'BACKDOORSUZ'} "
          f"(confidence {verdict['confidence']:.2f}, suspect {verdict['suspect']})")
    print(f"Report: {html_path}\n        {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
