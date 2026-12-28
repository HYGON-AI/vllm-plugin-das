# SPDX-License-Identifier: Apache-2.0
"""Compare a local GLM Rust render endpoint with the checkpoint's HF processor."""

import argparse
import base64
from io import BytesIO
import json
from pathlib import Path
import urllib.request

import msgspec
from PIL import Image
import torch
from transformers import Glm5NextImageProcessor


def tensor(item, name, dtype, shape):
    kind, dims, raw = item[name]["data"]
    if (kind != str(dtype).removeprefix("torch.") or dims != list(shape)
            or not isinstance(raw, msgspec.msgpack.Ext) or raw.code != 3):
        raise ValueError(f"unexpected v0.36 inline tensor format for {name}")
    return torch.frombuffer(bytearray(raw.data), dtype=dtype).reshape(shape)


def compare(reply, reference, *, image_token_id):
    features = reply["features"]
    encoded, = features["kwargs_data"]["image"]
    item = msgspec.msgpack.decode(base64.b64decode(encoded, validate=True))
    grid = tensor(item, "image_grid_thw", torch.int64, (3,))
    torch.testing.assert_close(grid, reference["image_grid_thw"][0])
    expected = reference["pixel_values"].to(torch.bfloat16)
    pixels = tensor(item, "pixel_values", torch.bfloat16, expected.shape)
    placeholder, = features["mm_placeholders"]["image"]
    # GLM merges each 2x2 patch group into one image token.
    length, offset = placeholder["length"], placeholder["offset"]
    mask = placeholder["is_embed"]
    tokens = reply["token_ids"]
    if (type(length) is not int or length <= 0 or length * 4 != expected.shape[0]
            or type(offset) is not int or offset < 0 or offset + length > len(tokens)
            or len(mask) != length or not all(bit is True for bit in mask)):
        raise ValueError("image placeholder does not cover the merged grid")
    # Correct pixels are not sufficient if the engine replaces a text token.
    positions = [i for i, token in enumerate(tokens) if token == image_token_id]
    if positions != list(range(offset, offset + length)):
        raise ValueError("image placeholder does not match the prompt token positions")
    torch.testing.assert_close(pixels, expected, rtol=0, atol=0)
    return length


def render(model, port, image):
    buf = BytesIO()
    image.save(buf, format="PNG")
    url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    content = [{"type": "image_url", "image_url": {"url": url}},
               {"type": "text", "text": "Describe the colors in the image."}]
    body = {"model": model, "messages": [{"role": "user", "content": content}]}
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions/render",
        data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=30) as response:
        reply = json.load(response)
    if reply["model"] != model:
        raise ValueError("unexpected render model")
    return reply


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    cfg = json.loads((Path(args.model) / "config.json").read_text(encoding="utf-8"))
    image_token_id = cfg["image_token_id"]
    if type(image_token_id) is not int or image_token_id < 0:
        raise ValueError("invalid image_token_id in checkpoint")
    processor = Glm5NextImageProcessor.from_pretrained(
        Path(args.model), local_files_only=True)
    for width, height in ((224, 224), (448, 448), (448, 224), (224, 448), (896, 896)):
        for label, color in (("blue", "#0000ff"), ("red", "#ff0000"),
                             ("green", "#00ff00"), ("pattern", "#0000ff")):
            image = Image.new("RGB", (width, height), color)
            if label == "pattern":
                # Off-grid edges reveal wrong patch order hidden by solid colors.
                image.paste("#ff0000", (5, 17, width // 2, height - 1))
                image.paste("#00ff00", (width // 2, 11, width - 2, height // 3))
            expected = processor(images=[image], return_tensors="pt")
            reply = render(args.model, args.port, image)
            length = compare(reply, expected, image_token_id=image_token_id)
            offset = reply["features"]["mm_placeholders"]["image"][0]["offset"]
            print(json.dumps(dict(size=width if width == height else None,
                                  width=width, height=height, fixture=label,
                                  image_tokens=length, offset=offset,
                                  grid=expected["image_grid_thw"][0].tolist(),
                                  bf16_equal=True)), flush=True)


if __name__ == "__main__":
    main()
