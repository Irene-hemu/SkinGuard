"""A preregistered spatial probe on the existing frozen PAD classifier."""

from math import isfinite


def controlled_crop(dimensions, modality):
    """Return a central crop when the padded result needs no upsampling."""
    if modality != "clinical_photo" or not dimensions or len(dimensions) != 2:
        return None
    short, long = sorted(dimensions)
    if short < 448 or long > 2 * short:
        return None
    return [.3, .3, .7, .7]


def read_crop_score(observation):
    if observation["status"] != "ok":
        return None
    scores = observation["scores"]
    if len(scores) != 1 or not isfinite(scores[0]) or not 0 <= scores[0] <= 1:
        raise ValueError("Crop tool must return one finite calibrated score")
    return (scores[0],)
