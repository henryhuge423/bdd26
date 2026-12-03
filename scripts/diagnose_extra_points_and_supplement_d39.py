"""D39: Native-mask attribution of extra points, train-vs-dev calibration transfer,
and preserve-then-supplement diagnostic on preserved P36/P38 records.

Zero GPU, zero detector forward passes. Reuses frozen P36 point records, frozen
P38 selection rules, and native PanNuke fold-1 masks. All supplementary models
and cutoffs are fit/selected strictly on the disjoint 120/120 training splits
and persisted before development records are opened.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from analyze_alignment_misses_d37 import read_objects, read_peaks
from evaluate_alignment_consensus_p36 import (
    ORIGINAL, RUNS, SHIFTED, admission, aggregate, consensus_groups,
    consensus_points, match_points, retained, score_points,
)
from evaluate_calibrated_consensus_p38 import (
    COUNTS, CUTOFFS, DECODERS, FEATURES, FILL, FIXED_IMAGES, FLOOR, RADIUS,
    RIDGE, calibration_split, digest, group_points, low_score_groups,
    qualities, sigmoid, write_csv, write_json,
)
from proposal_p3_utils import gt_objects
from train_proposal_p3 import DATA_SHA

EXPERIMENT = 'D39'
EXTRA_CATS = (
    'in_unmatched_gt_mask',
    'in_matched_gt_mask',
    'outside_mask_near_unmatched',
    'outside_mask_background',
)
DEDUP_RADIUS_PRIMARY = 4.0
DEDUP_RADII = (4.0, 3.0)
DIST_CAP_PX = 32.0
FEATURES_7 = FEATURES + ('min_dist_to_original_px',)
PRECISION_FLOORS = (0.75, 0.80)
NEAR_UNMATCHED_RADIUS = 6.0


def logistic_fit_general(features, labels, feature_names, ridge=RIDGE):
    """L2-regularized Newton logistic regression with standardized inputs."""
    x = np.asarray(features, dtype=float).reshape(-1, len(feature_names))
    y = np.asarray(labels, dtype=float)
    if not len(y) or len(x) != len(y) or not np.isfinite(x).all() or not np.isin(y, (0, 1)).all():
        raise ValueError('finite features and binary labels are required')
    if len(np.unique(y)) != 2:
        raise ValueError('both positive and negative examples are required')
    mean, scale = x.mean(0), x.std(0)
    scale[scale < 1e-8] = 1.0
    xx = np.column_stack((np.ones(len(x)), (x - mean) / scale))
    beta = np.zeros(xx.shape[1])
    penalty = np.diag([0.0] + [float(ridge)] * len(feature_names))
    objective = lambda b: float((np.logaddexp(0, xx @ b) - y * (xx @ b)).sum() + 0.5 * b @ penalty @ b)
    converged = False
    for iteration in range(100):
        p = sigmoid(xx @ beta)
        grad = xx.T @ (p - y) + penalty @ beta
        hess = xx.T @ ((p * (1.0 - p))[:, None] * xx) + penalty
        step = np.linalg.solve(hess, grad)
        prev = objective(beta)
        alpha = 1.0
        while alpha >= 2 ** -20 and objective(beta - alpha * step) > prev + 1e-10:
            alpha *= 0.5
        if alpha < 2 ** -20:
            raise ArithmeticError('logistic line search failed')
        beta -= alpha * step
        if np.max(np.abs(alpha * step)) < 1e-7:
            converged = True
            break
    if not converged or not np.isfinite(beta).all():
        raise ArithmeticError('logistic regression failed to converge')
    return dict(
        features=list(feature_names),
        mean=mean.tolist(),
        scale=scale.tolist(),
        beta=beta.tolist(),
        ridge=float(ridge),
        iterations=iteration + 1,
        converged=True,
        examples=int(len(y)),
        positives=int(y.sum()),
        objective=objective(beta),
    )


def score_logistic(feature_rows, model):
    if len(feature_rows) == 0:
        return np.empty(0, dtype=float)
    x = np.asarray(feature_rows, dtype=float).reshape(-1, len(model['features']))
    z = np.column_stack((np.ones(len(x)), (x - np.asarray(model['mean'])) / np.asarray(model['scale']))) @ np.asarray(model['beta'])
    return sigmoid(z)


def compute_roc_auc(scores, labels):
    """Exact rank-based ROC-AUC (handles ties with average rank)."""
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels, dtype=int)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(s, kind='mergesort')
    s_sorted = s[order]
    ranks = np.empty(len(s), dtype=float)
    i = 0
    while i < len(s):
        j = i + 1
        while j < len(s) and s_sorted[j] == s_sorted[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    pos_rank_sum = float(ranks[y == 1].sum())
    return float((pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def compute_average_precision(scores, labels):
    """Exact step-function average precision (tie-safe via unique thresholds)."""
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels, dtype=int)
    n_pos = int((y == 1).sum())
    if n_pos == 0:
        return None
    order = np.argsort(-s, kind='mergesort')
    s_desc = s[order]
    y_desc = y[order]
    distinct = np.where(np.diff(s_desc) != 0)[0]
    ends = np.append(distinct, len(s_desc) - 1)
    tps = np.cumsum(y_desc)[ends]
    counts = ends + 1
    precisions = tps / counts
    recalls = tps / n_pos
    prev_recalls = np.concatenate(([0.0], recalls[:-1]))
    return float(np.sum((recalls - prev_recalls) * precisions))


def build_oid_map(inst_map, typ_map, expected_objects):
    """Verify native mask reproduces expected_objects 1-to-1 and return oid -> gt_idx map."""
    recomputed = gt_objects(inst_map, typ_map)
    if len(recomputed) != len(expected_objects):
        raise ValueError(f'GT count mismatch: mask={len(recomputed)} csv={len(expected_objects)}')
    oids = [int(oid) for oid in np.unique(inst_map) if oid != 0]
    if len(oids) != len(recomputed):
        raise ValueError('oid count mismatch')
    oid_to_idx = {}
    for idx, (oid, rec, exp) in enumerate(zip(oids, recomputed, expected_objects)):
        cls, (cy, cx), interior, area = rec
        if (cls != exp['cls'] or cy != exp['center_y'] or cx != exp['center_x']
                or bool(interior) != bool(exp['interior']) or area != exp['area']):
            raise ValueError(f'GT object mismatch at idx={idx}: mask={rec} csv={exp}')
        oid_to_idx[oid] = idx
    return oid_to_idx


def attribute_extra_points(points, gt, inst_map, oid_to_idx):
    """Partition every unmatched point into 4 mutually exclusive native-mask categories."""
    pairs = match_points(points, gt)
    matched_gt = {int(g) for g, _ in pairs}
    used_pts = {int(p) for _, p in pairs}
    unmatched_gt_indices = [j for j in range(len(gt)) if j not in matched_gt]
    unmatched_centers = (
        np.asarray([gt[j][1] for j in unmatched_gt_indices], dtype=float)
        if unmatched_gt_indices else np.empty((0, 2), dtype=float)
    )
    h, w = inst_map.shape
    counts = {c: 0 for c in EXTRA_CATS}
    in_unmatched_dists = []
    in_unmatched_gt_set = set()
    in_unmatched_dead_gt_set = set()
    in_unmatched_dead_pts = 0
    point_labels = []
    for p_idx, pt in enumerate(points):
        if p_idx in used_pts:
            point_labels.append('matched')
            continue
        py, px = float(pt[0]), float(pt[1])
        iy = int(np.clip(np.rint(py), 0, h - 1))
        ix = int(np.clip(np.rint(px), 0, w - 1))
        oid = int(inst_map[iy, ix])
        if oid > 0:
            gt_idx = oid_to_idx[oid]
            if gt_idx in matched_gt:
                counts['in_matched_gt_mask'] += 1
                point_labels.append('in_matched_gt_mask')
            else:
                counts['in_unmatched_gt_mask'] += 1
                point_labels.append('in_unmatched_gt_mask')
                cy, cx = gt[gt_idx][1]
                d = float(np.hypot(py - cy, px - cx))
                in_unmatched_dists.append(d)
                in_unmatched_gt_set.add(gt_idx)
                if gt[gt_idx][0] == 4 and gt[gt_idx][2]:
                    in_unmatched_dead_pts += 1
                    in_unmatched_dead_gt_set.add(gt_idx)
        else:
            if len(unmatched_centers):
                dmin = float(np.sqrt(((unmatched_centers - np.array([py, px])) ** 2).sum(1)).min())
            else:
                dmin = float('inf')
            if dmin <= NEAR_UNMATCHED_RADIUS:
                counts['outside_mask_near_unmatched'] += 1
                point_labels.append('outside_mask_near_unmatched')
            else:
                counts['outside_mask_background'] += 1
                point_labels.append('outside_mask_background')
    return dict(
        counts=counts,
        extra_total=sum(counts.values()),
        in_unmatched_dists=in_unmatched_dists,
        unique_unmatched_gt_hit=len(in_unmatched_gt_set),
        unique_unmatched_dead_hit=len(in_unmatched_dead_gt_set),
        in_unmatched_dead_pts=in_unmatched_dead_pts,
        point_labels=point_labels,
    )


def summarize_attribution(per_image_attrs):
    totals = {c: sum(a['counts'][c] for a in per_image_attrs) for c in EXTRA_CATS}
    extra = sum(totals.values())
    dists = [d for a in per_image_attrs for d in a['in_unmatched_dists']]
    arr = np.asarray(dists, dtype=float)
    return dict(
        extra_total=int(extra),
        counts={c: int(v) for c, v in totals.items()},
        shares={c: (float(v / extra) if extra else None) for c, v in totals.items()},
        unique_unmatched_gt_with_in_mask_point=int(sum(a['unique_unmatched_gt_hit'] for a in per_image_attrs)),
        unique_unmatched_dead_with_in_mask_point=int(sum(a['unique_unmatched_dead_hit'] for a in per_image_attrs)),
        in_unmatched_dead_points=int(sum(a['in_unmatched_dead_pts'] for a in per_image_attrs)),
        in_unmatched_distance_px=dict(
            count=int(len(arr)),
            median=float(np.median(arr)) if len(arr) else None,
            p90=float(np.percentile(arr, 90)) if len(arr) else None,
            within_4px=int((arr <= 4.0).sum()) if len(arr) else 0,
            within_5px=int((arr <= 5.0).sum()) if len(arr) else 0,
            above_5px=int((arr > 5.0).sum()) if len(arr) else 0,
        ),
    )


def supplementary_groups(groups, original_points, dedup_radius):
    """Select candidate groups whose center is strictly beyond dedup_radius from every original point."""
    if not groups:
        return []
    if not original_points:
        out = []
        for g in groups:
            item = dict(g)
            item['min_dist_to_original_px'] = DIST_CAP_PX
            item['features_7'] = list(g['features']) + [DIST_CAP_PX]
            out.append(item)
        return out
    orig = np.asarray(original_points, dtype=float).reshape(-1, 2)
    out = []
    for g in groups:
        pos = np.asarray(g['position'], dtype=float)
        dmin = float(np.sqrt(((orig - pos) ** 2).sum(1)).min())
        if dmin > dedup_radius:
            item = dict(g)
            item['min_dist_to_original_px'] = min(dmin, DIST_CAP_PX)
            item['raw_min_dist_to_original_px'] = dmin
            item['features_7'] = list(g['features']) + [min(dmin, DIST_CAP_PX)]
            out.append(item)
    return out


def marginal_labels_for_image(supp_groups, original_points, gt):
    """Label each supplementary group 1 iff it matches an originally-missed GT nucleus."""
    if not supp_groups:
        return []
    orig_pairs = match_points(original_points, gt)
    orig_hit_gt = {int(g) for g, _ in orig_pairs}
    missed_gt = [gt[j] for j in range(len(gt)) if j not in orig_hit_gt]
    if not missed_gt:
        return [0] * len(supp_groups)
    supp_pairs = match_points([g['position'] for g in supp_groups], missed_gt)
    hit_supp = {int(p) for _, p in supp_pairs}
    return [int(j in hit_supp) for j in range(len(supp_groups))]


def filter_supplement(supp_groups, mode, rule, scores=None):
    if rule.get('reject_all'):
        return []
    if mode == 'support':
        return [g['position'] for g in supp_groups if g['support'] * 15 >= rule['votes'] * g['usable']]
    if mode in ('p38_quality', 'marginal_6f', 'marginal_7f'):
        return [g['position'] for g, val in zip(supp_groups, scores) if val >= rule['cutoff']]
    raise ValueError(mode)


def choose_supplement_rule(records, mode, precision_floor):
    """Choose cutoff maximizing combined (original + accepted supplement) F1 at precision >= floor.

    If no supplementary threshold yields precision >= floor while adding >=1 point,
    check whether keeping 0 supplementary points (reject_all) is admissible.
    """
    candidates = (
        [dict(votes=v) for v in range(1, 16)]
        if mode == 'support'
        else [dict(cutoff=t) for t in CUTOFFS]
    )
    grid = []
    for rule in candidates:
        total = matched = points = added_pts = 0
        for orig_pts, supp, gt, sc in records:
            extra = filter_supplement(supp, mode, rule, sc)
            added_pts += len(extra)
            combined = list(orig_pts) + extra
            s = score_points(combined, gt)
            total += s['total']; matched += s['matched']; points += s['candidates']
        prec = matched / points if points else None
        f1 = 2 * matched / (points + total) if (points + total) else 0.0
        grid.append(dict(**rule, matched=matched, points=points, total=total,
                         added_points=added_pts, precision=prec, f1=f1))
    eligible = [r for r in grid if r['points'] > 0 and r['precision'] >= precision_floor]
    if not eligible:
        return dict(reject_all=True, selection_failure='no_rule_at_precision_floor',
                    precision_floor=precision_floor), grid
    selected = max(eligible, key=lambda r: (r['f1'], r.get('votes', r.get('cutoff'))))
    selected = dict(selected, precision_floor=precision_floor)
    return selected, grid


def binned_reliability(records_by_split):
    """Compute binned calibration curves (quality deciles, support 1..15, max-score deciles)."""
    def _summarize_bins(items, key_fn, bin_labels):
        out = []
        for label in bin_labels:
            sub = [r for r in items if key_fn(r) == label]
            n = len(sub)
            out.append(dict(
                bin=label,
                count=n,
                matched_r3_rate=(float(np.mean([r['matched_r3'] for r in sub])) if n else None),
                in_any_mask_rate=(float(np.mean([r['in_any_mask'] for r in sub])) if n else None),
                mean_quality=(float(np.mean([r['quality'] for r in sub])) if n else None),
            ))
        return out

    q_bins = [f'{i/10:.1f}-{(i+1)/10:.1f}' for i in range(10)]
    s_bins = [f'{i/10:.1f}-{(i+1)/10:.1f}' for i in range(1, 10)]
    v_bins = [str(v) for v in range(1, 16)]

    def q_key(r):
        idx = min(9, max(0, int(np.floor(r['quality'] * 10.0))))
        return q_bins[idx]

    def s_key(r):
        idx = min(8, max(0, int(np.floor(r['max_score'] * 10.0)) - 1))
        return s_bins[idx]

    result = {}
    for split_name, items in records_by_split.items():
        y_r3 = [r['matched_r3'] for r in items]
        y_mask = [r['in_any_mask'] for r in items]
        metrics = {}
        for sname in ('support_fraction', 'max_score_logit', 'quality'):
            sv = [r[sname] for r in items]
            metrics[sname] = dict(
                roc_auc_r3=compute_roc_auc(sv, y_r3),
                ap_r3=compute_average_precision(sv, y_r3),
                roc_auc_mask=compute_roc_auc(sv, y_mask),
                ap_mask=compute_average_precision(sv, y_mask),
            )
        result[split_name] = dict(
            groups=len(items),
            overall_matched_r3_rate=(float(np.mean(y_r3)) if items else None),
            overall_in_any_mask_rate=(float(np.mean(y_mask)) if items else None),
            ranking=metrics,
            by_quality=_summarize_bins(items, q_key, q_bins),
            by_support=_summarize_bins(items, lambda r: str(r['support']), v_bins),
            by_max_score=_summarize_bins(items, s_key, s_bins),
        )
    return result


def load_verified_role(p36_folder, p38_folder, role, inst_arr, typ_arr, input_log):
    manifest = json.loads((p36_folder / 'preservation_manifest.json').read_text())
    for part in ('original.json', 'objects.csv', 'points.npz'):
        name = f'{role}_{part}'
        p = p36_folder / name
        h = digest(p)
        exp = manifest[name]
        if h != exp['sha256'] or p.stat().st_size != exp['bytes']:
            raise ValueError(f'P36 preserved input changed: {p}')
        input_log[f'p36/{p36_folder.name}/{name}'] = dict(sha256=h, bytes=p.stat().st_size)
    rows = json.loads((p36_folder / f'{role}_original.json').read_text())
    ids = [int(r['image']) for r in rows]
    expected_n = 240 if role == 'training' else 522
    if len(ids) != len(set(ids)) or len(ids) != expected_n:
        raise ValueError(f'unexpected image count for {role}: {len(ids)}')
    objects = read_objects(p36_folder / f'{role}_objects.csv')
    for i in ids:
        objects.setdefault(i, [])
    peaks = read_peaks(p36_folder / f'{role}_points.npz', ids)
    gt = {i: [(r['cls'], (r['center_y'], r['center_x']), r['interior'], r['area']) for r in objects[i]] for i in ids}
    oid_maps = {i: build_oid_map(inst_arr[i], typ_arr[i], objects[i]) for i in ids}
    # Verify P38 selection.json & saved P38 decoder counts
    p38_sel_path = p38_folder / 'selection.json'
    p38_sel = json.loads(p38_sel_path.read_text())
    input_log[f'p38/{p38_folder.name}/selection.json'] = dict(sha256=digest(p38_sel_path), bytes=p38_sel_path.stat().st_size)
    p36_sel = json.loads((p36_folder / 'selected_rule.json').read_text())
    p38_saved = {}
    for dec in DECODERS:
        p = p38_folder / f'{role}_{dec}.json'
        p38_saved[dec] = {int(r['image']): r for r in json.loads(p.read_text())}
        input_log[f'p38/{p38_folder.name}/{p.name}'] = dict(sha256=digest(p), bytes=p.stat().st_size)
    return ids, objects, peaks, gt, oid_maps, rows, p36_sel, p38_sel, p38_saved


def render_d39(image, gt, inst_map, oid_to_idx, panels, path, title):
    from PIL import Image, ImageDraw, ImageFont
    side = 640; scale = side / 256.0; margin = 28; gap = 36; top = 120; height = 760
    canvas = Image.new('RGB', (2 * side + 2 * margin + gap, 2 * height + top), 'white')
    d = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype('DejaVuSans.ttf', 19)
    except OSError:
        font = ImageFont.load_default(size=19)
    d.text((margin, 10), title, font=font, fill='black')
    d.text((margin, 42), 'Green +: matched | Orange x: extra IN unmatched nucleus | Magenta x: duplicate in matched | Red x: outside mask', font=font, fill='black')
    d.text((margin, 72), 'Cyan/Yellow circles: annotated centers (Yellow = missed; numbers = interior Dead indices)', font=font, fill='black')
    rgb = Image.fromarray(np.asarray(image, np.uint8)).resize((side, side), Image.Resampling.NEAREST)
    color_map = dict(
        matched='#19b453',
        in_unmatched_gt_mask='#ff8c00',
        in_matched_gt_mask='#cc22cc',
        outside_mask_near_unmatched='#ff3654',
        outside_mask_background='#d90429',
    )
    for panel, (label, points) in enumerate(panels):
        left = margin + (panel % 2) * (side + gap)
        base = top + (panel // 2) * height
        canvas.paste(rgb, (left, base + 50))
        pairs = match_points(points, gt)
        hit = {int(g) for g, _ in pairs}
        attr = attribute_extra_points(points, gt, inst_map, oid_to_idx)
        in_unm = attr['counts']['in_unmatched_gt_mask']
        bg = attr['counts']['outside_mask_near_unmatched'] + attr['counts']['outside_mask_background']
        d.text((left, base), f'{label}: {len(pairs)}/{len(gt)} hit | extra {attr["extra_total"]} (inMask={in_unm}, out={bg})', font=font, fill='black')
        xy = lambda p: (left + (p[1] + 0.5) * scale, base + 50 + (p[0] + 0.5) * scale)
        for j, (cls, center, interior, _) in enumerate(gt):
            x, y = xy(center)
            c = '#00c7e5' if panel == 0 else ('#19b453' if j in hit else '#ffbf00')
            d.ellipse((x - 7, y - 7, x + 7, y + 7), outline=c, width=2)
            if cls == 4 and interior:
                d.text((x + 5, y - 20), str(j), font=font, fill='#ffbf00', stroke_width=1, stroke_fill='black')
        for pt, lbl in zip(points, attr['point_labels']):
            x, y = xy(pt)
            c = color_map[lbl]
            if lbl == 'matched':
                d.line((x - 6, y, x + 6, y), fill=c, width=3)
                d.line((x, y - 6, x, y + 6), fill=c, width=3)
            else:
                d.line((x - 6, y - 6, x + 6, y + 6), fill=c, width=3)
                d.line((x - 6, y + 6, x + 6, y - 6), fill=c, width=3)
    canvas.save(path, dpi=(150, 150))


def fit_supplement_selection(p36_folder, p38_folder, out, inst_arr, typ_arr, input_log):
    ids, objects, peaks, gt, oid_maps, rows, p36_sel, p38_sel, p38_saved = load_verified_role(
        p36_folder, p38_folder, 'training', inst_arr, typ_arr, input_log
    )
    cal_ids, sel_ids = calibration_split(ids)
    if cal_ids != p38_sel['calibration_images'] or sel_ids != p38_sel['selection_images']:
        raise ValueError('calibration split mismatch with P38')
    groups = {i: low_score_groups(peaks[i][FILL]) for i in ids}
    orig_pts = {i: retained(peaks[i]['white'][ORIGINAL]) for i in ids}
    p38_q = {i: qualities(groups[i], p38_sel['fit']) for i in ids}

    # Verify exact P38 parity on training role
    for i in ids:
        s = score_points(orig_pts[i], gt[i])
        if any(s[k] != p38_saved['original'][i][k] for k in COUNTS):
            raise ValueError(f'training original parity failed on image {i}')

    # Collect train_select calibration records for Part 2
    sel_cal_records = []
    for i in sel_ids:
        gs = groups[i]
        pairs = match_points([g['position'] for g in gs], gt[i])
        hit_g = {int(p) for _, p in pairs}
        h, w = inst_arr[i].shape
        for j, (g, qv) in enumerate(zip(gs, p38_q[i])):
            iy = int(np.clip(np.rint(g['position'][0]), 0, h - 1))
            ix = int(np.clip(np.rint(g['position'][1]), 0, w - 1))
            sel_cal_records.append(dict(
                matched_r3=int(j in hit_g),
                in_any_mask=int(inst_arr[i][iy, ix] > 0),
                quality=float(qv),
                support=int(g['support']),
                support_fraction=float(g['features'][2]),
                max_score_logit=float(g['features'][0]),
                max_score=float(sigmoid(g['features'][0])),
            ))

    by_radius = {}
    for dedup_r in DEDUP_RADII:
        supp = {i: supplementary_groups(groups[i], orig_pts[i], dedup_r) for i in ids}
        x6, x7, y = [], [], []
        for i in cal_ids:
            lbls = marginal_labels_for_image(supp[i], orig_pts[i], gt[i])
            for g, lv in zip(supp[i], lbls):
                x6.append(g['features'])
                x7.append(g['features_7'])
                y.append(lv)
        m6 = logistic_fit_general(x6, y, FEATURES)
        m7 = logistic_fit_general(x7, y, FEATURES_7)
        rules = {}
        grids = {}
        for mode in ('support', 'p38_quality', 'marginal_6f', 'marginal_7f'):
            recs = []
            for i in sel_ids:
                if mode == 'support':
                    sc = None
                elif mode == 'p38_quality':
                    sc = qualities(supp[i], p38_sel['fit'])
                elif mode == 'marginal_6f':
                    sc = score_logistic([g['features'] for g in supp[i]], m6)
                else:
                    sc = score_logistic([g['features_7'] for g in supp[i]], m7)
                recs.append((orig_pts[i], supp[i], gt[i], sc))
            for pf in PRECISION_FLOORS:
                tag = f'{mode}_pf{int(round(pf * 100))}'
                rules[tag], grids[tag] = choose_supplement_rule(recs, mode, pf)
        by_radius[str(dedup_r)] = dict(
            dedup_radius_px=dedup_r,
            calibration_supp_groups=len(y),
            calibration_supp_positives=int(sum(y)),
            marginal_6f_fit=m6,
            marginal_7f_fit=m7,
            rules=rules,
            selection_grid=grids,
        )

    selection = dict(
        experiment=EXPERIMENT,
        model=p36_folder.name,
        calibration_images=cal_ids,
        selection_images=sel_ids,
        image_sets_disjoint=True,
        detector_forward_passes=0,
        development_records_opened=0,
        by_radius=by_radius,
    )
    write_json(out / 'selection.json', selection)
    return selection, sel_cal_records


def evaluate_development(p36_folder, p38_folder, out, selection, sel_cal_records, images_arr, inst_arr, typ_arr, input_log):
    ids, objects, peaks, gt, oid_maps, rows, p36_sel, p38_sel, p38_saved = load_verified_role(
        p36_folder, p38_folder, 'development', inst_arr, typ_arr, input_log
    )
    tissue = {int(r['image']): r['tissue'] for r in rows}
    cr = p36_sel['consensus']
    p36_thr = p36_sel['threshold']['threshold']

    # Part 1: verify P38 parity + native mask attribution across all 5 decoders
    attr_by_decoder = {d: [] for d in DECODERS}
    dev_cal_records = []
    groups_map = {}
    orig_map = {}
    p38_q_map = {}
    p38_displays_cache = {}

    for i in ids:
        gs = low_score_groups(peaks[i][FILL])
        qv = qualities(gs, p38_sel['fit'])
        orig = retained(peaks[i]['white'][ORIGINAL])
        groups_map[i] = gs
        orig_map[i] = orig
        p38_q_map[i] = qv

        displays = dict(
            original=orig,
            p36_threshold=retained(peaks[i]['white'][ORIGINAL], p36_thr),
            p36_consensus=consensus_points(consensus_groups(peaks[i][cr['fill']], cr['radius']), cr['votes']),
            support_only=group_points(gs, 'support_only', p38_sel['rules']['support_only'], qv),
            calibrated=group_points(gs, 'calibrated', p38_sel['rules']['calibrated'], qv),
        )
        for dec, pts in displays.items():
            cnt = score_points(pts, gt[i])
            if any(cnt[k] != p38_saved[dec][i][k] for k in COUNTS):
                raise ValueError(f'P38 dev replay mismatch: {p36_folder.name} {dec} img {i}')
            attr_by_decoder[dec].append(attribute_extra_points(pts, gt[i], inst_arr[i], oid_maps[i]))
        if i in FIXED_IMAGES:
            p38_displays_cache[i] = displays

        # Part 2: dev calibration records
        pairs_all = match_points([g['position'] for g in gs], gt[i])
        hit_g = {int(p) for _, p in pairs_all}
        h, w = inst_arr[i].shape
        for j, (g, q_val) in enumerate(zip(gs, qv)):
            iy = int(np.clip(np.rint(g['position'][0]), 0, h - 1))
            ix = int(np.clip(np.rint(g['position'][1]), 0, w - 1))
            dev_cal_records.append(dict(
                matched_r3=int(j in hit_g),
                in_any_mask=int(inst_arr[i][iy, ix] > 0),
                quality=float(q_val),
                support=int(g['support']),
                support_fraction=float(g['features'][2]),
                max_score_logit=float(g['features'][0]),
                max_score=float(sigmoid(g['features'][0])),
            ))

    part1_attribution = {dec: summarize_attribution(attr_by_decoder[dec]) for dec in DECODERS}
    part2_calibration = binned_reliability(dict(train_select=sel_cal_records, development=dev_cal_records))

    # Part 3: Preserve-then-Supplement evaluation (frozen rules + descriptive Pareto sweep)
    part3 = {}
    orig_hits_by_img = {i: {int(g) for g, _ in match_points(orig_map[i], gt[i])} for i in ids}
    orig_rows = [dict(image=i, tissue=tissue[i], **score_points(orig_map[i], gt[i])) for i in ids]
    write_json(out / 'development_original.json', orig_rows)

    for dedup_r in DEDUP_RADII:
        rkey = str(dedup_r)
        cfg = selection['by_radius'][rkey]
        m6 = cfg['marginal_6f_fit']
        m7 = cfg['marginal_7f_fit']
        supp_map = {i: supplementary_groups(groups_map[i], orig_map[i], dedup_r) for i in ids}
        scores_map = {
            'p38_quality': {i: qualities(supp_map[i], p38_sel['fit']) for i in ids},
            'marginal_6f': {i: score_logistic([g['features'] for g in supp_map[i]], m6) for i in ids},
            'marginal_7f': {i: score_logistic([g['features_7'] for g in supp_map[i]], m7) for i in ids},
        }
        # Evaluate supplementary pool oracle & marginal stats
        pool_total = pool_pos = pool_dead_pos = 0
        for i in ids:
            lbls = marginal_labels_for_image(supp_map[i], orig_map[i], gt[i])
            pool_total += len(lbls)
            pool_pos += sum(lbls)
            missed_dead = [gt[i][j] for j in range(len(gt[i])) if j not in orig_hits_by_img[i] and gt[i][j][0] == 4 and gt[i][j][2]]
            if missed_dead and supp_map[i]:
                pool_dead_pos += len(match_points([g['position'] for g in supp_map[i]], missed_dead))

        rule_results = {}
        for mode in ('support', 'p38_quality', 'marginal_6f', 'marginal_7f'):
            for pf in PRECISION_FLOORS:
                tag = f'{mode}_pf{int(round(pf * 100))}'
                rule = cfg['rules'][tag]
                per_img = []
                attrs = []
                gained = lost = gained_dead = lost_dead = added_points = 0
                for i in ids:
                    sc = None if mode == 'support' else scores_map[mode][i]
                    added = filter_supplement(supp_map[i], mode, rule, sc)
                    added_points += len(added)
                    comb = list(orig_map[i]) + added
                    cnt = score_points(comb, gt[i])
                    per_img.append(dict(image=i, tissue=tissue[i], **cnt))
                    attrs.append(attribute_extra_points(comb, gt[i], inst_arr[i], oid_maps[i]))
                    new_hits = {int(g) for g, _ in match_points(comb, gt[i])}
                    oh = orig_hits_by_img[i]
                    gained += len(new_hits - oh)
                    lost += len(oh - new_hits)
                    for j in new_hits - oh:
                        if gt[i][j][0] == 4 and gt[i][j][2]:
                            gained_dead += 1
                    for j in oh - new_hits:
                        if gt[i][j][0] == 4 and gt[i][j][2]:
                            lost_dead += 1
                if dedup_r == DEDUP_RADIUS_PRIMARY:
                    write_json(out / f'development_pts_{tag}.json', per_img)
                rule_results[tag] = dict(
                    rule=rule,
                    counts={k: int(sum(r[k] for r in per_img)) for k in COUNTS},
                    rates=aggregate(per_img),
                    added_points=int(added_points),
                    gained_vs_original=int(gained),
                    lost_vs_original=int(lost),
                    gained_dead_vs_original=int(gained_dead),
                    lost_dead_vs_original=int(lost_dead),
                    extra_attribution=summarize_attribution(attrs),
                )

        # Descriptive Pareto frontier sweep (dev, clearly labeled diagnostic)
        pareto = {}
        for mode in ('support', 'p38_quality', 'marginal_7f'):
            grid_rows = []
            cands = ([dict(votes=v) for v in range(1, 16)] if mode == 'support'
                     else [dict(cutoff=t) for t in CUTOFFS])
            for cand in cands:
                per_img = []
                added_pts = 0
                for i in ids:
                    sc = None if mode == 'support' else scores_map[mode][i]
                    added = filter_supplement(supp_map[i], mode, cand, sc)
                    added_pts += len(added)
                    per_img.append(dict(image=i, tissue=tissue[i], **score_points(list(orig_map[i]) + added, gt[i])))
                cnts = {k: int(sum(r[k] for r in per_img)) for k in COUNTS}
                rates = aggregate(per_img)
                grid_rows.append(dict(**cand, added_points=int(added_pts), **cnts,
                                      precision=rates['precision'], recall=rates['overall_recall'],
                                      dead_recall=rates['dead_recall']))
            pareto[mode] = grid_rows

        part3[rkey] = dict(
            dedup_radius_px=dedup_r,
            dev_supp_pool=dict(total_groups=int(pool_total), marginal_positives=int(pool_pos),
                               marginal_positive_rate=(float(pool_pos / pool_total) if pool_total else None),
                               recoverable_missed_interior_dead=int(pool_dead_pos)),
            frozen_rules=rule_results,
            descriptive_pareto=pareto,
        )

    # Part 4: Fixed-image figures and case records for P22_M_s19 and P15_J_s19
    fixed_cases = []
    if p36_folder.name in ('P22_M_s19', 'P15_J_s19'):
        rkey = str(DEDUP_RADIUS_PRIMARY)
        cfg = selection['by_radius'][rkey]
        m7 = cfg['marginal_7f_fit']
        for i in FIXED_IMAGES:
            supp = supplementary_groups(groups_map[i], orig_map[i], DEDUP_RADIUS_PRIMARY)
            sc7 = score_logistic([g['features_7'] for g in supp], m7)
            pts_supp_sup = list(orig_map[i]) + filter_supplement(supp, 'support', cfg['rules']['support_pf80'])
            pts_supp_m7 = list(orig_map[i]) + filter_supplement(supp, 'marginal_7f', cfg['rules']['marginal_7f_pf80'], sc7)
            render_d39(
                images_arr[i], gt[i], inst_arr[i], oid_maps[i],
                [
                    ('Original (0.5)', orig_map[i]),
                    ('P38 Calibrated (replace)', p38_displays_cache[i]['calibrated']),
                    ('Preserve + Support (pf80)', pts_supp_sup),
                    ('Preserve + Marginal7f (pf80)', pts_supp_m7),
                ],
                out / 'figures' / f'{p36_folder.name}_{i:04d}.png',
                f'D39 {p36_folder.name} dev image {i} ({tissue[i]})',
            )
            # Track key fixed objects
            watch = {1482: (7, 10, 51, 55), 1037: (78, 75, 67), 178: (), 776: (7, 9, 12)}.get(i, ())
            for dec_name, pts in (
                ('original', orig_map[i]),
                ('p38_calibrated', p38_displays_cache[i]['calibrated']),
                ('preserve_support_pf80', pts_supp_sup),
                ('preserve_marginal7f_pf80', pts_supp_m7),
            ):
                hits = {int(g) for g, _ in match_points(pts, gt[i])}
                for obj_idx in watch:
                    if obj_idx < len(gt[i]):
                        cy, cx = gt[i][obj_idx][1]
                        dmin = float(min((np.hypot(p[0] - cy, p[1] - cx) for p in pts), default=float('inf')))
                        fixed_cases.append(dict(
                            model=p36_folder.name, image=i, object_idx=obj_idx,
                            cls=gt[i][obj_idx][0], interior=bool(gt[i][obj_idx][2]),
                            center=[cy, cx], decoder=dec_name,
                            matched=obj_idx in hits,
                            nearest_point_px=(dmin if np.isfinite(dmin) else None),
                        ))

    summary = dict(
        experiment=EXPERIMENT,
        model=p36_folder.name,
        part1_extra_attribution=part1_attribution,
        part2_calibration_transfer=part2_calibration,
        part3_preserve_then_supplement=part3,
        fixed_cases=fixed_cases,
    )
    write_json(out / 'summary.json', summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--p36-root', type=Path, required=True)
    parser.add_argument('--p38-root', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    input_log = {}

    # Verify PanNuke fold1 arrays against DATA_SHA
    for fname in ('images.npy', 'inst.npy', 'type.npy'):
        p = args.data / fname
        h = digest(p)
        if h != DATA_SHA[f'fold1/{fname}']:
            raise ValueError(f'fold1/{fname} sha256 mismatch: {h}')
        input_log[f'fold1/{fname}'] = dict(sha256=h, bytes=p.stat().st_size)
    images_arr = np.load(args.data / 'images.npy', mmap_mode='r')
    inst_arr = np.load(args.data / 'inst.npy', mmap_mode='r')
    typ_arr = np.load(args.data / 'type.npy', mmap_mode='r')

    keys = [f'{e}_{a}_s{s}' for e, a, s in RUNS]
    selections = {}
    sel_cal_map = {}
    for key in keys:
        out = args.out / key
        out.mkdir()
        (out / 'figures').mkdir()
        selections[key], sel_cal_map[key] = fit_supplement_selection(
            args.p36_root / key, args.p38_root / key, out, inst_arr, typ_arr, input_log
        )
        print(json.dumps(dict(event='selected', model=key, seconds=round(time.monotonic() - started, 2))), flush=True)

    sel_hashes = {k: digest(args.out / k / 'selection.json') for k in keys}
    write_json(args.out / 'selection_complete.json', dict(
        experiment=EXPERIMENT, models=keys, development_records_opened=0,
        selection_sha256=sel_hashes, script_sha256=digest(__file__),
    ))

    # Open development records only after all training selections are written
    summaries = {}
    for key in keys:
        summaries[key] = evaluate_development(
            args.p36_root / key, args.p38_root / key, args.out / key,
            selections[key], sel_cal_map[key], images_arr, inst_arr, typ_arr, input_log
        )
        print(json.dumps(dict(event='evaluated', model=key, seconds=round(time.monotonic() - started, 2))), flush=True)

    # Paired admission checks on primary dedup_radius=4.0 rules
    decisions = {}
    rule_tags = [f'{m}_pf{int(round(pf * 100))}' for m in ('support', 'p38_quality', 'marginal_6f', 'marginal_7f') for pf in PRECISION_FLOORS]
    for tag in rule_tags:
        for exp, arm in (('P15', 'J'), ('P22', 'M')):
            paired = {
                str(seed): dict(
                    F1=json.loads((args.out / f'{exp}_C_s{seed}' / f'development_pts_{tag}.json').read_text()),
                    T1=json.loads((args.out / f'{exp}_{arm}_s{seed}' / f'development_pts_{tag}.json').read_text()),
                )
                for seed in (19, 1)
            }
            decisions[f'{exp}:{arm}:vs_C:pts_{tag}'] = admission(paired)
        for exp, arm in (('P15', 'J'), ('P22', 'M')):
            paired = {
                str(seed): dict(
                    F1=json.loads((args.out / f'{exp}_{arm}_s{seed}' / 'development_original.json').read_text()),
                    T1=json.loads((args.out / f'{exp}_{arm}_s{seed}' / f'development_pts_{tag}.json').read_text()),
                )
                for seed in (19, 1)
            }
            decisions[f'{exp}:{arm}:pts_{tag}_vs_original'] = admission(paired)

    result = dict(
        experiment=EXPERIMENT,
        detectors=summaries,
        decisions=decisions,
        inputs=input_log,
        elapsed_seconds=time.monotonic() - started,
        detector_forward_passes=0,
    )
    write_json(args.out / 'D39_RESULTS.json', result)
    payload = {
        str(p.relative_to(args.out)): dict(bytes=p.stat().st_size, sha256=digest(p))
        for p in sorted(args.out.rglob('*')) if p.is_file()
    }
    write_json(args.out / 'preservation_manifest.json', payload)
    write_json(args.out / 'complete.json', dict(
        experiment=EXPERIMENT,
        models=len(keys),
        exit_code=0,
        figures=sum(1 for p in args.out.rglob('*.png')),
        elapsed_seconds=time.monotonic() - started,
    ))


if __name__ == '__main__':
    main()
