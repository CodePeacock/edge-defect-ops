import numpy as np

from src.visualization.evaluator import (
    BoxRecord,
    compute_iou,
    load_yolo_ground_truth,
    match_predictions,
    render_comparison_canvas,
    resolve_label_path,
)


def test_resolve_label_path_swaps_images_to_labels(tmp_path):
    img = tmp_path / "images" / "test" / "scratches_1.jpg"
    expected = tmp_path / "labels" / "test" / "scratches_1.txt"
    assert resolve_label_path(img) == expected


def test_load_yolo_ground_truth_and_matching(tmp_path):
    lbl = tmp_path / "sample.txt"
    lbl.write_text("5 0.5 0.5 0.4 0.4\n0 0.2 0.2 0.2 0.2\n", encoding="utf-8")

    gt = load_yolo_ground_truth(lbl, img_w=200, img_h=200)
    assert len(gt) == 2
    assert gt[0].class_name == "scratches"
    assert gt[0].bbox_xyxy == (60.0, 60.0, 140.0, 140.0)

    preds = [
        BoxRecord(5, "scratches", (62.0, 62.0, 138.0, 138.0), confidence=0.92),
        BoxRecord(5, "scratches", (10.0, 10.0, 30.0, 30.0), confidence=0.80),
        BoxRecord(0, "crazing", (20.0, 20.0, 45.0, 60.0), confidence=0.70),
        BoxRecord(0, "crazing", (20.0, 20.0, 60.0, 60.0), confidence=0.10),
    ]
    ev = match_predictions(gt, preds, iou_threshold=0.70, conf_threshold=0.25)
    assert len(ev.tp_preds) == 1
    assert len(ev.fp_preds) == 2
    assert len(ev.fn_gts) == 1
    assert ev.fn_gts[0].class_name == "crazing"

    fp_by_cls = {box.class_name: iou for box, iou in ev.fp_preds}
    assert fp_by_cls["scratches"] == 0.0
    assert 0.5 < fp_by_cls["crazing"] < 0.7
    assert compute_iou(gt[0].bbox_xyxy, preds[0].bbox_xyxy) > 0.85


def test_render_comparison_canvas_modes():
    img = np.zeros((200, 200, 3), dtype=np.uint8)
    gt = [BoxRecord(5, "scratches", (40.0, 40.0, 120.0, 120.0))]
    preds = [
        BoxRecord(5, "scratches", (42.0, 42.0, 118.0, 118.0), confidence=0.88),
        BoxRecord(5, "scratches", (50.0, 50.0, 100.0, 100.0), confidence=0.40),
    ]
    ev = match_predictions(gt, preds)

    side = render_comparison_canvas(img, gt, ev, mode="side_by_side", target_pane_size=200)
    overlay = render_comparison_canvas(img, gt, ev, mode="overlay", target_pane_size=200)

    assert side.shape[1] == 200 * 2 + 6
    assert overlay.shape[1] == 200
    assert side.shape[0] == 200 + 34
