"""
Smart Panorama — Stages 1–6 pipeline (project root entry point)
=================================================================
Run from the repository root::

    python main.py

Stages run **in order**, not in parallel: each stage needs the previous
stage’s outputs (arrays for the next computation). You *could* later
parallelize **across unrelated image pairs** (different workers per pair),
but within one pair the chain is always preprocess -> detect -> match -> stitch.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import pandas as pd

# Import modules from `src/` when launching `python main.py` from repo root
_REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.join(_REPO_ROOT, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from classify import run_stage6
from match import find_preprocessed_pair_ids, run_pair
from preprocess import run_batch
from segment import evaluate_on_voc_binary_iou, segment_image_file
from stitch import stitch_pair


def _output_path_for_csv(abs_path: str) -> str:
    """Repo-relative path using forward slashes (no machine-specific absolute paths)."""
    return os.path.relpath(abs_path, _REPO_ROOT).replace("\\", "/")


def _resolve_voc_root(voc_root_arg: str) -> str:
    """
    Resolve VOC root robustly and require JPEGImages + SegmentationClass.
    Raises a clear error instead of silently skipping VOC evaluation.
    """
    parent = os.path.dirname(_REPO_ROOT)
    candidates: List[str] = []
    if os.path.isabs(voc_root_arg):
        candidates.append(voc_root_arg)
    else:
        candidates.append(os.path.join(_REPO_ROOT, voc_root_arg))
        candidates.append(os.path.join(parent, voc_root_arg))

    # Official tar extracts to: data/voc/VOCdevkit/VOC2012 (not data/voc/VOC2012).
    for extra in (
        os.path.join(parent, "data", "voc", "VOCdevkit", "VOC2012"),
        os.path.join(parent, "data", "voc", "VOC2012"),
    ):
        if extra not in candidates:
            candidates.append(extra)

    seen: set[str] = set()
    unique: List[str] = []
    for c in candidates:
        ab = os.path.abspath(c)
        if ab not in seen:
            seen.add(ab)
            unique.append(ab)

    for cand in unique:
        jpg = os.path.join(cand, "JPEGImages")
        seg = os.path.join(cand, "SegmentationClass")
        if os.path.isdir(jpg) and os.path.isdir(seg):
            return cand

    checked = "\n  - ".join(unique)
    raise FileNotFoundError(
        "VOC dataset is required for Stage 5, but was not found.\n"
        f"Checked:\n  - {checked}\n"
        "Expected VOC root to contain: JPEGImages and SegmentationClass."
    )


def _try_resolve_voc_root(voc_root_arg: str) -> Optional[str]:
    """Best-effort VOC root resolver; returns None when not found."""
    try:
        return _resolve_voc_root(voc_root_arg)
    except FileNotFoundError:
        return None


def _voc_root_for_classification(args: argparse.Namespace) -> Optional[str]:
    """VOC path with JPEGImages + SegmentationClass (same as Stage 5). Stage 6 also needs Annotations."""
    r = _try_resolve_voc_root(args.voc_root)
    if r is not None:
        return r
    if not args.allow_missing_voc:
        try:
            return _resolve_voc_root(args.voc_root)
        except FileNotFoundError:
            return None
    return None


# ──────────────────────────────────────────────────────────────────────────────
# Pipeline - Stages 1 -> 4
# ──────────────────────────────────────────────────────────────────────────────


def run_pipeline_stages(
    input1_dir: str,
    input2_dir: str,
    preprocessed_dir: str,
    panorama_dir: str,
    max_pairs: int,
    nfeatures: int = 5000,
    match_ratio: float = 0.75,
    ransac_thresh: float = 5.0,
    skip_stage1_if_present: bool = False,
) -> tuple[pd.DataFrame, List[str]]:
    """
    Execute Stage 1 (batch), then for each pair Stages 2–3 via ``run_pair``
    and Stage 4 ``stitch_pair``.

    Returns
    -------
    metrics : DataFrame with per-pair statistics
    saved_paths : list of panorama JPG paths that were written
    """
    preprocessed_dir = os.path.abspath(preprocessed_dir)
    panorama_dir = os.path.abspath(panorama_dir)
    os.makedirs(panorama_dir, exist_ok=True)

    print("\n" + "=" * 60)
    print("  STAGE 1 — Preprocessing (batch)")
    print("=" * 60)

    have_npy = bool(find_preprocessed_pair_ids(preprocessed_dir))
    if skip_stage1_if_present and have_npy:
        print(f"[main] Skipping Stage 1; using existing .npy under '{preprocessed_dir}'")
    else:
        run_batch(
            input1_dir=input1_dir,
            input2_dir=input2_dir,
            output_dir=preprocessed_dir,
            max_pairs=max_pairs,
            save_npy=True,
        )

    pair_ids = find_preprocessed_pair_ids(preprocessed_dir)
    if not pair_ids:
        raise RuntimeError(
            f"No paired *_a_gray.npy / *_b_gray.npy in '{preprocessed_dir}'. "
            "Run Stage 1 or fix paths."
        )
    pair_ids = pair_ids[:max_pairs]

    print("\n" + "=" * 60)
    print("  STAGES 2-4 - Detect -> Match -> Stitch (per pair)")
    print("=" * 60)

    rows: List[Dict[str, Any]] = []
    saved_paths: List[str] = []

    for i, pair_id in enumerate(pair_ids):
        t0 = time.time()

        kp_a, _da, kp_b, _db, good, color_a, color_b = run_pair(
            preprocessed_dir,
            pair_id,
            nfeatures=nfeatures,
            ratio=match_ratio,
        )

        if color_a is None or color_b is None:
            rows.append(
                {
                    "pair_id": pair_id,
                    "kp_a": len(kp_a),
                    "kp_b": len(kp_b),
                    "good_matches": len(good),
                    "stitched": "NO_COLOR_NPY",
                    "time_sec": round(time.time() - t0, 2),
                    "output": "",
                    "shape": "",
                }
            )
            print(
                f"  [{i+1}/{len(pair_ids)}] {pair_id}: skip stitch (missing *_color.npy)"
            )
            continue

        pano = stitch_pair(
            color_a,
            color_b,
            good,
            kp_a,
            kp_b,
            ransac_reproj_threshold=ransac_thresh,
        )
        elapsed = time.time() - t0

        if pano is None:
            rows.append(
                {
                    "pair_id": pair_id,
                    "kp_a": len(kp_a),
                    "kp_b": len(kp_b),
                    "good_matches": len(good),
                    "stitched": "FAILED",
                    "time_sec": round(elapsed, 2),
                    "output": "",
                    "shape": "",
                }
            )
            print(
                f"  [{i+1}/{len(pair_ids)}] {pair_id}: stitch failed ({len(good)} matches)"
            )
            continue

        out_name = f"panorama_{i+1:03d}.jpg"
        out_path = os.path.join(panorama_dir, out_name)
        cv2.imwrite(out_path, pano)
        saved_paths.append(out_path)

        h, w = pano.shape[:2]
        rows.append(
            {
                "pair_id": pair_id,
                "kp_a": len(kp_a),
                "kp_b": len(kp_b),
                "good_matches": len(good),
                "stitched": "OK",
                "time_sec": round(elapsed, 2),
                "output": _output_path_for_csv(out_path),
                "shape": f"{w}x{h}",
            }
        )
        print(
            f"  [{i+1}/{len(pair_ids)}] {pair_id}: "
            f"{len(good)} matches -> {out_name}  ({elapsed:.2f}s)"
        )

    df = pd.DataFrame(rows)
    metrics_path = os.path.join(panorama_dir, "stitching_metrics.csv")
    df.to_csv(metrics_path, index=False)
    print(f"\n[main] Metrics saved -> {_output_path_for_csv(metrics_path)}")
    return df, saved_paths


def run_stage5_segmentation(
    panorama_paths: List[str],
    segmentation_dir: str,
    voc_root: str,
    n_segments: int = 6,
    spatial_weight: float = 0.35,
    voc_samples: int = 20,
    bg_mode: str = "border",
) -> None:
    """
    Stage 5:
    - Segment stitched panorama outputs (UDIS-D based)
    - Evaluate binary IoU on VOC
    """
    segmentation_dir = os.path.abspath(segmentation_dir)
    os.makedirs(segmentation_dir, exist_ok=True)

    print("\n" + "=" * 60)
    print("  STAGE 5 — Segmentation (Panorama + VOC)")
    print("=" * 60)

    # A) Segment panorama images produced in Stage 4
    if panorama_paths:
        pano_out = os.path.join(segmentation_dir, "panorama_dataset")
        os.makedirs(pano_out, exist_ok=True)
        pano_rows: List[Dict[str, str]] = []
        for p in panorama_paths:
            try:
                rec = segment_image_file(
                    image_path=p,
                    output_dir=pano_out,
                    n_segments=n_segments,
                    spatial_weight=spatial_weight,
                    prefix="pano",
                )
                pano_rows.append(rec)
            except Exception as e:
                print(f"[Stage 5] Skip panorama segmentation for '{p}': {e}")

        if pano_rows:
            pano_csv = os.path.join(segmentation_dir, "panorama_segmentation_report.csv")
            pd.DataFrame(pano_rows).to_csv(pano_csv, index=False)
            print(f"[Stage 5] Panorama segmentation done: {len(pano_rows)} image(s)")
            print(f"[Stage 5] Saved panorama report -> {_output_path_for_csv(pano_csv)}")
        else:
            print("[Stage 5] Panorama segmentation skipped: no valid panorama images")
    else:
        print("[Stage 5] Panorama segmentation skipped: no Stage 4 outputs found")

    # B) Evaluate on VOC masks (binary foreground IoU) - required
    iou_df = evaluate_on_voc_binary_iou(
        voc_root=voc_root,
        n_samples=voc_samples,
        n_segments=n_segments,
        spatial_weight=spatial_weight,
        background_mode=bg_mode,
    )
    if len(iou_df) > 0:
        mean_iou = float(iou_df["iou"].mean())
        iou_csv = os.path.join(segmentation_dir, "voc_binary_iou.csv")
        iou_df.to_csv(iou_csv, index=False)
        print(f"[Stage 5] VOC binary IoU mean ({len(iou_df)} imgs): {mean_iou:.4f}")
        print(f"[Stage 5] Saved IoU report    -> {_output_path_for_csv(iou_csv)}")
    else:
        raise RuntimeError("VOC IoU evaluation produced no valid samples.")


def parse_args():
    p = argparse.ArgumentParser(
        description="Run Smart Panorama pipeline Stages 1-6 (preprocess -> classify)"
    )
    p.add_argument("--input1", default="data/udis/test/input1", help="UDIS-D left images")
    p.add_argument("--input2", default="data/udis/test/input2", help="UDIS-D right images")
    p.add_argument(
        "--preprocessed",
        default="outputs/preprocessed",
        help="Stage 1 .npy output folder",
    )
    p.add_argument(
        "--panoramas",
        default="outputs",
        help="Where to write panorama_*.jpg and stitching_metrics.csv",
    )
    p.add_argument("--pairs", type=int, default=5, help="Max UDIS-D pairs to process")
    p.add_argument("--nfeatures", type=int, default=5000)
    p.add_argument("--ratio", type=float, default=0.75, help="Lowe ratio (Stage 3)")
    p.add_argument("--ransac", type=float, default=5.0, help="RANSAC px threshold (Stage 4)")
    p.add_argument(
        "--skip-stage1-if-present",
        action="store_true",
        help="If preprocessed .npy already exists, skip Stage 1",
    )
    p.add_argument(
        "--no-segmentation",
        action="store_true",
        help="Disable Stage 5 segmentation",
    )
    p.add_argument(
        "--seg-output",
        default="outputs/segmentation",
        help="Stage 5 output folder",
    )
    p.add_argument(
        "--seg-segments",
        type=int,
        default=6,
        help="K value for Stage 5 K-means segmentation",
    )
    p.add_argument(
        "--seg-spatial-weight",
        type=float,
        default=0.35,
        help="XY feature weight for Stage 5 segmentation",
    )
    p.add_argument(
        "--seg-bg-mode",
        default="border",
        choices=["border", "largest"],
        help="Background cluster mode for VOC binary IoU",
    )
    p.add_argument(
        "--voc-root",
        default="../data/voc/VOCdevkit/VOC2012",
        help="VOC root containing JPEGImages + SegmentationClass (tar layout: VOCdevkit/VOC2012)",
    )
    p.add_argument(
        "--voc-samples",
        type=int,
        default=20,
        help="Number of VOC samples for Stage 5 IoU evaluation",
    )
    p.add_argument(
        "--allow-missing-voc",
        action="store_true",
        help="If set, continue without VOC IoU when VOC dataset is missing",
    )
    p.add_argument(
        "--no-classification",
        action="store_true",
        help="Disable Stage 6 (VOC HOG + LinearSVM classifier)",
    )
    p.add_argument(
        "--cls-output",
        default="outputs/classification",
        help="Stage 6 output folder (CSV + joblib)",
    )
    p.add_argument(
        "--cls-max-train",
        type=int,
        default=4000,
        help="Max VOC bbox crops for training (speed)",
    )
    p.add_argument(
        "--cls-max-val",
        type=int,
        default=1500,
        help="Max VOC bbox crops for validation",
    )
    p.add_argument("--cls-C", type=float, default=1.0, help="LinearSVC C")
    p.add_argument(
        "--cls-demo-proba",
        action="store_true",
        help="Refit SVC(probability=True) on a small subset (slower demo)",
    )
    p.add_argument("--cls-demo-proba-samples", type=int, default=2500)
    p.add_argument(
        "--cls-pano-segments",
        type=int,
        default=6,
        help="K-means regions when classifying panorama crops in Stage 6",
    )
    p.add_argument(
        "--cls-panorama-limit",
        type=int,
        default=1,
        help="How many stitched panoramas to run segment-classify on (0 = skip panorama demo)",
    )
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    t_start = time.time()

    df, pano_paths = run_pipeline_stages(
        input1_dir=os.path.join(_REPO_ROOT, args.input1),
        input2_dir=os.path.join(_REPO_ROOT, args.input2),
        preprocessed_dir=os.path.join(_REPO_ROOT, args.preprocessed),
        panorama_dir=os.path.join(_REPO_ROOT, args.panoramas),
        max_pairs=args.pairs,
        nfeatures=args.nfeatures,
        match_ratio=args.ratio,
        ransac_thresh=args.ransac,
        skip_stage1_if_present=args.skip_stage1_if_present,
    )

    if not args.no_segmentation:
        if args.allow_missing_voc:
            resolved_voc_root = _try_resolve_voc_root(args.voc_root)
            if resolved_voc_root is None:
                print("\n[main] WARNING: VOC dataset not found; Stage 5 VOC IoU will be skipped.")
                print("[main] Tip: pass --voc-root with a valid VOC2012 path to enable IoU.")
                print("[main] Continuing because --allow-missing-voc is enabled.")
        else:
            resolved_voc_root = _resolve_voc_root(args.voc_root)

        if resolved_voc_root is not None:
            run_stage5_segmentation(
                panorama_paths=pano_paths,
                segmentation_dir=os.path.join(_REPO_ROOT, args.seg_output),
                voc_root=resolved_voc_root,
                n_segments=args.seg_segments,
                spatial_weight=args.seg_spatial_weight,
                voc_samples=args.voc_samples,
                bg_mode=args.seg_bg_mode,
            )
        else:
            # VOC is optional only when user explicitly allows missing dataset.
            print("\n" + "=" * 60)
            print("  STAGE 5 — Segmentation (Panorama only)")
            print("=" * 60)
            if pano_paths:
                pano_out = os.path.join(os.path.join(_REPO_ROOT, args.seg_output), "panorama_dataset")
                os.makedirs(pano_out, exist_ok=True)
                pano_rows: List[Dict[str, str]] = []
                for p in pano_paths:
                    try:
                        rec = segment_image_file(
                            image_path=p,
                            output_dir=pano_out,
                            n_segments=args.seg_segments,
                            spatial_weight=args.seg_spatial_weight,
                            prefix="pano",
                        )
                        pano_rows.append(rec)
                    except Exception as e:
                        print(f"[Stage 5] Skip panorama segmentation for '{p}': {e}")
                if pano_rows:
                    pano_csv = os.path.join(_REPO_ROOT, args.seg_output, "panorama_segmentation_report.csv")
                    pd.DataFrame(pano_rows).to_csv(pano_csv, index=False)
                    print(f"[Stage 5] Panorama segmentation done: {len(pano_rows)} image(s)")
                    print(f"[Stage 5] Saved panorama report -> {_output_path_for_csv(pano_csv)}")
                else:
                    print("[Stage 5] Panorama segmentation skipped: no valid panorama images")
            else:
                print("[Stage 5] Panorama segmentation skipped: no Stage 4 outputs found")

    if not args.no_classification:
        voc_cls = _voc_root_for_classification(args)
        ann_dir = os.path.join(voc_cls, "Annotations") if voc_cls else ""
        if voc_cls and os.path.isdir(ann_dir):
            print("\n" + "=" * 60)
            print("  STAGE 6 — Object classification (VOC crops + optional panorama)")
            print("=" * 60)
            try:
                run_stage6(
                    voc_root=voc_cls,
                    output_dir=os.path.join(_REPO_ROOT, args.cls_output),
                    max_train_crops=args.cls_max_train,
                    max_val_crops=args.cls_max_val,
                    C=args.cls_C,
                    demo_proba=args.cls_demo_proba,
                    demo_proba_samples=args.cls_demo_proba_samples,
                    panorama_paths=pano_paths if args.cls_panorama_limit > 0 else None,
                    pano_segments=args.cls_pano_segments,
                    panorama_limit=args.cls_panorama_limit,
                )
            except Exception as e:
                print(f"[Stage 6] Failed: {e}")
        elif voc_cls:
            print("\n[main] Stage 6 skipped: VOC Annotations/ missing (extract from trainval tar).")
        else:
            print("\n[main] Stage 6 skipped: VOC root not found (--voc-root or --allow-missing-voc).")

    print("\n" + "=" * 60)
    print("  SUMMARY")
    print("=" * 60)
    print(df.to_string(index=False))
    print(f"\n[main] Total wall time: {time.time() - t_start:.2f}s")
