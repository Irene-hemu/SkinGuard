from skinguard.phase4_crop import controlled_crop, read_crop_score


def test_crop_is_fixed_and_refuses_images_requiring_upsampling():
    assert controlled_crop([448, 896], "clinical_photo") == [0.3, 0.3, 0.7, 0.7]
    for dimensions, modality in (([447, 600], "clinical_photo"), ([448, 900], "clinical_photo"),
                                 ([512, 512], "dermoscopy"), (None, "clinical_photo")):
        assert controlled_crop(dimensions, modality) is None


def test_crop_score_distinguishes_missing_from_malformed_success():
    assert read_crop_score({"status": "unavailable"}) is None
    assert read_crop_score({"status": "ok", "scores": [0.0]}) == (0.0,)
