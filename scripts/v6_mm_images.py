"""Verify actual tensor order on the 20 pilot examples. No model inference."""

import json
import torch
import transformers as tf
from v6_mm_input import MODEL, RUN, cards, message
from v6_mm_infer import images


def main():
    proc = tf.AutoProcessor.from_pretrained(MODEL, local_files_only=True)
    proc.tokenizer.padding_side = "left"
    library = cards()
    rows = [r for r in json.loads((RUN / "inputs.json").read_text()) if r["pilot"]]
    assert len(rows) == 20
    for r in rows:
        pics = images(r)
        messages = [
            proc.apply_chat_template(
                message(r, arm, rev, library),
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            for arm, rev in [("M1", 0), ("M4", 1)]
        ]
        x = proc(text=messages, images=pics * 2, padding=True, return_tensors="pt")
        assert x.image_grid_thw.tolist() == [[1, 20, 20]] * 10
        solo = torch.cat(
            [
                proc.image_processor(images=[im], return_tensors="pt").pixel_values
                for im in pics
            ]
        )
        torch.testing.assert_close(
            x.pixel_values, torch.cat([solo, solo]), atol=0, rtol=0
        )
        assert (
            x.input_ids == proc.tokenizer.convert_tokens_to_ids("<|image_pad|>")
        ).sum(1).tolist() == [500, 500]
    print(
        "20 pilot batches match per-image preprocessing in exact order, 500 image tokens each"
    )


if __name__ == "__main__":
    main()
