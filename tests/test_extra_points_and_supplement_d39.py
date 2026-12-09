"""Focused unit tests for D39 extra-point attribution, calibration metrics, and preserve-then-supplement."""
import numpy as np
import pytest

from diagnose_extra_points_and_supplement_d39 import (
    DIST_CAP_PX,
    EXTRA_CATS,
    FEATURES_7,
    attribute_extra_points,
    binned_reliability,
    build_oid_map,
    choose_supplement_rule,
    compute_average_precision,
    compute_roc_auc,
    filter_supplement,
    logistic_fit_general,
    marginal_labels_for_image,
    score_logistic,
    summarize_attribution,
    supplementary_groups,
)


def _synthetic_mask_and_gt():
    inst = np.zeros((64, 64), dtype=np.int32)
    typ = np.zeros((64, 64), dtype=np.int32)
    # Nucleus 1: interior Dead centered at (20, 20), 9x9 square (area=81)
    inst[16:25, 16:25] = 10
    typ[16:25, 16:25] = 4
    # Nucleus 2: interior Neoplastic centered at (40, 40), 9x9 square (area=81)
    inst[36:45, 36:45] = 20
    typ[36:45, 36:45] = 1
    expected = [
        dict(cls=4, center_y=20, center_x=20, interior=True, area=81),
        dict(cls=1, center_y=40, center_x=40, interior=True, area=81),
    ]
    gt = [(4, (20, 20), True, 81), (1, (40, 40), True, 81)]
    return inst, typ, expected, gt


def test_build_oid_map_and_mask_attribution_four_categories():
    inst, typ, expected, gt = _synthetic_mask_and_gt()
    oid_map = build_oid_map(inst, typ, expected)
    assert oid_map == {10: 0, 20: 1}

    # Points:
    # 0: (40, 40) -> matches nucleus 2
    # 1: (42, 42) -> duplicate inside matched nucleus 2
    # 2: (16, 20) -> inside unmatched nucleus 1, dist=4.0 (>3 px)
    # 3: (15, 20) -> outside mask (inst=0), dist=5.0 <= 6.0 from unmatched nucleus 1
    # 4: (5, 5)   -> outside mask, far background
    pts = [(40.0, 40.0), (42.0, 42.0), (16.0, 20.0), (15.0, 20.0), (5.0, 5.0)]
    attr = attribute_extra_points(pts, gt, inst, oid_map)
    assert attr['extra_total'] == 4
    assert attr['counts'] == dict(
        in_unmatched_gt_mask=1,
        in_matched_gt_mask=1,
        outside_mask_near_unmatched=1,
        outside_mask_background=1,
    )
    assert attr['unique_unmatched_gt_hit'] == 1
    assert attr['unique_unmatched_dead_hit'] == 1
    assert attr['in_unmatched_dead_pts'] == 1
    assert np.isclose(attr['in_unmatched_dists'][0], 4.0)
    assert attr['point_labels'] == [
        'matched',
        'in_matched_gt_mask',
        'in_unmatched_gt_mask',
        'outside_mask_near_unmatched',
        'outside_mask_background',
    ]
    summ = summarize_attribution([attr])
    assert summ['extra_total'] == 4
    assert all(np.isclose(summ['shares'][c], 0.25) for c in EXTRA_CATS)
    assert summ['in_unmatched_distance_px']['within_4px'] == 1


def test_build_oid_map_rejects_mismatch():
    inst, typ, expected, _ = _synthetic_mask_and_gt()
    bad = [dict(expected[0], area=99), expected[1]]
    with pytest.raises(ValueError):
        build_oid_map(inst, typ, bad)


def test_attribution_empty_image_and_clipping():
    inst = np.zeros((32, 32), dtype=np.int32)
    typ = np.zeros((32, 32), dtype=np.int32)
    oid_map = build_oid_map(inst, typ, [])
    attr = attribute_extra_points([(-0.4, 31.8)], [], inst, oid_map)
    assert attr['counts']['outside_mask_background'] == 1
    assert attr['extra_total'] == 1


def test_roc_auc_and_ap_exact_with_ties():
    scores = [0.9, 0.7, 0.7, 0.2]
    labels = [1, 1, 0, 0]
    # Ranks: 0.9->4, 0.7->2.5, 0.7->2.5, 0.2->1; pos rank sum = 6.5; AUC = (6.5 - 3)/4 = 0.875
    assert np.isclose(compute_roc_auc(scores, labels), 0.875)
    # AP at distinct thresholds:
    # s>=0.9: tp=1, n=1, P=1.0, R=0.5 -> +0.5
    # s>=0.7: tp=2, n=3, P=2/3, R=1.0 -> +0.5 * (2/3) = 1/3
    assert np.isclose(compute_average_precision(scores, labels), 0.5 + 1.0 / 3.0)
    assert compute_roc_auc([0.5, 0.5], [0, 0]) is None
    assert compute_average_precision([0.5, 0.5], [0, 0]) is None


def test_supplementary_groups_dedup_and_marginal_labels():
    _, _, _, gt = _synthetic_mask_and_gt()
    orig_pts = [(40.0, 40.0)]  # matches nucleus 2; nucleus 1 is missed
    groups = [
        dict(position=[41.0, 40.0], support=10, usable=15, features=[1.0, 0.8, 10 / 15, 0.5, 0.1, 0.2]),
        dict(position=[20.5, 20.0], support=12, usable=15, features=[0.5, 0.3, 12 / 15, 0.6, 0.1, 0.2]),
        dict(position=[5.0, 5.0], support=3, usable=15, features=[-1.0, -1.2, 3 / 15, 1.5, 0.2, 0.3]),
    ]
    supp = supplementary_groups(groups, orig_pts, dedup_radius=4.0)
    assert len(supp) == 2
    assert supp[0]['position'] == [20.5, 20.0]
    assert np.isclose(supp[0]['min_dist_to_original_px'], np.hypot(19.5, 20.0))
    assert supp[1]['min_dist_to_original_px'] == DIST_CAP_PX  # hypot(35,35) > 32 capped
    assert len(supp[0]['features_7']) == 7

    labels = marginal_labels_for_image(supp, orig_pts, gt)
    assert labels == [1, 0]


def test_logistic_fit_7f_and_supplement_selection():
    rng = np.random.default_rng(42)
    x_pos = rng.normal(loc=1.5, scale=0.4, size=(40, 7))
    x_neg = rng.normal(loc=-1.5, scale=0.4, size=(40, 7))
    x = np.vstack([x_pos, x_neg])
    y = [1] * 40 + [0] * 40
    model = logistic_fit_general(x, y, FEATURES_7)
    assert model['converged'] and len(model['beta']) == 8
    probs = score_logistic(x, model)
    assert probs[:40].mean() > 0.9 and probs[40:].mean() < 0.1

    _, _, _, gt = _synthetic_mask_and_gt()
    orig = [(40.0, 40.0)]
    supp = [
        dict(position=[20.0, 20.0], support=12, usable=15, features=[0] * 6, features_7=[0] * 7),
        dict(position=[5.0, 5.0], support=2, usable=15, features=[0] * 6, features_7=[0] * 7),
    ]
    rule, grid = choose_supplement_rule([(orig, supp, gt, np.array([0.9, 0.1]))], 'marginal_7f', 0.80)
    assert not rule.get('reject_all')
    kept = filter_supplement(supp, 'marginal_7f', rule, np.array([0.9, 0.1]))
    assert kept == [[20.0, 20.0]]


def test_binned_reliability_structure():
    items = [
        dict(matched_r3=1, in_any_mask=1, quality=0.85, support=12, support_fraction=0.8, max_score_logit=1.2, max_score=0.77),
        dict(matched_r3=0, in_any_mask=1, quality=0.25, support=4, support_fraction=4 / 15, max_score_logit=-1.0, max_score=0.27),
    ]
    out = binned_reliability(dict(train_select=items, development=items))
    assert np.isclose(out['development']['ranking']['quality']['roc_auc_r3'], 1.0)
    assert len(out['development']['by_quality']) == 10
    assert len(out['development']['by_support']) == 15
    assert len(out['development']['by_max_score']) == 9


def test_pareto_aggregate_keys_and_render_d39(tmp_path):
    from diagnose_extra_points_and_supplement_d39 import aggregate, render_d39, score_points

    inst, typ, expected, gt = _synthetic_mask_and_gt()
    oid_map = build_oid_map(inst, typ, expected)
    pts = [(20.0, 20.0), (40.5, 40.0), (5.0, 5.0)]
    per_img = [dict(image=0, tissue="Breast", **score_points(pts, gt))]
    rates = aggregate(per_img)
    assert set(("precision", "recall", "dead_recall")).issubset(rates.keys())
    assert np.isclose(rates["recall"], 1.0)
    assert np.isclose(rates["precision"], 2.0 / 3.0)
    assert np.isclose(rates["dead_recall"], 1.0)

    img = np.full((64, 64, 3), 200, dtype=np.uint8)
    out_png = tmp_path / "d39_test.png"
    render_d39(
        img, gt, inst, oid_map,
        [("Original", [(40.0, 40.0)]), ("P38", pts), ("Supp1", pts), ("Supp2", pts)],
        out_png,
        "D39 unit render",
    )
    assert out_png.is_file() and out_png.stat().st_size > 1000
