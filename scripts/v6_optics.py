import numpy as np
from PIL import Image


def optics(i):
    with Image.open(f"../Data/ddi_data/Files_files/{i:06d}.png") as im:
        rgb = np.asarray(im.convert("RGB").resize((96, 96)), float)
    y, x = np.indices((96, 96))
    rim = np.maximum(abs(x - 47.5), abs(y - 47.5)) > 36
    background = np.median(rgb[rim], axis=0)
    distance = np.linalg.norm(rgb - background, axis=2)
    peak = distance >= max(25, np.percentile(distance, 90))
    central = peak[24:72, 24:72].sum() / max(1, peak.sum())
    blue = (rgb[:, :, 2] > rgb[:, :, 0] + 20)[rim].mean()
    red = np.mean(rgb[:, :, 0] - rgb[:, :, 1])
    spread = np.std(distance)
    # CIE Lab using D65 white
    s = background / 255
    linear = np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4)
    yz = (
        np.array([[0.2126729, 0.7151522, 0.072175], [0.0193339, 0.119192, 0.9503041]])
        @ linear
        / [1, 1.08883]
    )
    fy, fz = np.where(yz > 0.008856, np.cbrt(yz), 7.787 * yz + 16 / 116)
    ita = np.degrees(np.arctan((116 * fy - 66) / (200 * (fy - fz) + 1e-8)))
    return dict(
        center=round(central, 3),
        blue=round(blue, 3),
        red=round(red, 1),
        spread=round(spread, 1),
        ita=round(ita, 2),
    )
