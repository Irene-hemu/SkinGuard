"""Offline BiomedCLIP features for DDI and external PAD bank."""

import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
from PIL import Image
from torchvision import transforms as T

root = Path("../Data/PAD-UFES-20")
pad = pd.read_csv(root / "metadata.csv").sort_values("img_id")
names = {}
for path in sorted((root / "images").glob("*.zip")):
    archive = zipfile.ZipFile(path)
    for entry in archive.namelist():
        names[Path(entry).name] = archive, entry

ids = np.load(".runtime/replay/v1/dmy.npz")["ddi_ids"]
transform = T.Compose(
    [
        T.Resize(224, interpolation=T.InterpolationMode.BICUBIC),
        T.CenterCrop(224),
        T.ToTensor(),
        T.Normalize(
            (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)
        ),
    ]
)


def views():
    for i in ids:
        with Image.open(f"../Data/ddi_data/Files_files/{i:06d}.png") as image:
            rgb = image.convert("RGB")
            w, h = rgb.size
            yield transform(rgb)
            yield transform(rgb.crop((w // 4, h // 4, 3 * w // 4, 3 * h // 4)))
    for name in pad.img_id:
        archive, entry = names[name]
        with Image.open(io.BytesIO(archive.read(entry))) as image:
            yield transform(image.convert("RGB"))


@torch.inference_mode()
def extract():
    state = torch.load(".runtime/biomed.bin", map_location="cpu", weights_only=True)
    model = timm.create_model("vit_base_patch16_224", num_classes=0)
    model.load_state_dict(
        {k[13:]: v for k, v in state.items() if k.startswith("visual.trunk.")}
    )
    model.eval().cuda()
    projection = state["visual.head.proj.weight"].cuda()
    features = []
    batch = []
    for tensor in views():
        batch.append(tensor)
        if len(batch) == 48:
            features.append((model(torch.stack(batch).cuda()) @ projection.T).cpu())
            batch.clear()
    if batch:
        features.append((model(torch.stack(batch).cuda()) @ projection.T).cpu())
    vectors = torch.nn.functional.normalize(torch.cat(features)).numpy()
    n = 2 * len(ids)
    np.savez(
        ".runtime/v6_images.npz",
        ids=ids,
        full=vectors[:n:2],
        center=vectors[1:n:2],
        external=vectors[n:],
        labels=pad.diagnostic.isin(["MEL", "BCC", "SCC"]).astype(int).values,
    )
    print(vectors.shape)


if __name__ == "__main__":
    extract()
