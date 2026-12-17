from src.data_prep.prepare_neu_det import voc_box_to_yolo


def test_voc_box_to_yolo_normalization_and_clipping():
    xc, yc, bw, bh = voc_box_to_yolo(-10, 20, 220, 120, img_w=200, img_h=200)
    assert 0.0 <= xc <= 1.0
    assert 0.0 <= yc <= 1.0
    assert 0.0 < bw <= 1.0
    assert 0.0 < bh <= 1.0
    assert abs(bw - 1.0) < 1e-6
    assert abs(bh - 0.5) < 1e-6
