"""Opt-in optical triage for one field or one proposed thick region per row."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from .active_review import Case, Evidence, Tool, compare
from .focus_metrics import downsample_gray, focus_metrics, is_defocused
from .local_vision import LocalVision


def _number(row, key, upper=None):
    value = row[key]
    if (type(value) not in (int, float) or not math.isfinite(value)
            or value < 0 or (upper is not None and value > upper)):
        raise ValueError(f"invalid {key}")
    return value


def _open(root, row, key):
    path = (root / row[key]).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("input outside case directory")
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if row.get(key + "_sha256", digest) != digest:
        raise ValueError(f"{key} digest mismatch")
    with Image.open(io.BytesIO(raw)) as im:
        if min(im.size) < 3 or im.mode != "RGB":
            raise ValueError("expected an RGB field or prediction")
        return im.copy(), digest


def _preview(image, side, mask=False):
    im = image.copy()
    im.info.clear()
    im.thumbnail((side, side), Image.Resampling.NEAREST if mask else Image.Resampling.LANCZOS)
    # Pad very narrow crops for vision encoders, without changing their aspect ratio.
    if min(im.size) < 64:
        im = ImageOps.pad(im, (max(64, im.width), max(64, im.height)), color=(96, 96, 96))
    stream = io.BytesIO()
    im.save(stream, format="PNG")
    return stream.getvalue()


def _detail(photo, central):
    width, height = photo.size
    w, h = min(width, 320), min(height, 320)
    if central:
        x, y = (width-w)//2, (height-h)//2
    else:
        def contrast(point):
            i, j = point
            return np.asarray(photo.crop((i, j, i+w, j+h)).convert("L")).std()
        x, y = max([(0, 0), (0, height-h), (width-w, 0), (width-w, height-h)],
                   key=contrast)
    return Evidence({"crop_xywh": [x, y, w, h]},
                    _preview(photo.crop((x, y, x+w, y+h)), 320))


def _grid(photo, reference):
    gray = downsample_gray(np.asarray(photo.convert("L")))
    if min(gray.shape) < 3:
        raise ValueError("field too narrow for local focus")
    ratios = []
    weak = textured = 0
    for band in np.array_split(gray, 3):
        for tile in np.array_split(band, 3, axis=1):
            m = focus_metrics(tile)
            if m["contrast"] < 4:
                ratios.append(None)
            else:
                ratios.append(round(m["score"] / reference, 3))
                textured += 1
                weak += int(is_defocused(m["score"], reference))
    return Evidence({"focus_ratios_row_major": ratios, "weak": weak, "textured": textured})


def build_case(row, root):
    """Adapt archived, already matched inputs. Never read a human label or a vote."""
    key = row["id"]
    if not isinstance(key, str) or not key.strip():
        raise ValueError("empty id")
    photo, source_hash = _open(root, row, "image")
    if row["kind"] == "patch":
        from .patch_review import patch_case
        if photo.size != (384, 384):
            raise ValueError("expected native 384x384 marked crop")
        buffer = io.BytesIO()
        photo.info.clear()
        photo.save(buffer, "PNG", compress_level=2)
        return patch_case(row, buffer.getvalue())
    initial = _preview(photo, 256)
    tools = {}
    if max(photo.size) > 256:
        tools["center"] = Tool("Larger central crop at stored resolution.",
                               lambda: _detail(photo, True))
    if max(photo.size) > 320:
        tools["corner"] = Tool("Most textured corner at stored resolution.",
                               lambda: _detail(photo, False))

    if row["kind"] == "field":
        focus = _number(row, "focus")
        ref = _number(row, "focus_ref")
        contrast = _number(row, "contrast")
        if not ref:
            raise ValueError("positive matching focus reference required")
        tools["grid"] = Tool(
            "3 by 3 local sharpness check. Null indicates low texture, not blur.",
            lambda: _grid(photo, ref))

        def rule(obs):
            weak = obs.facts["weak"]
            return "REVIEW" if (is_defocused(focus, ref) and contrast >= 4
                                or weak >= 5) else "ACCEPT"

        question = ("Is the field usable? Refer for severe blur or a defective view. "
                    "A focus ratio below 0.4 indicates likely defocus when contrast >= 4. "
                    "Accept a sharp or simply empty field. Never drop a field.")
        case = Case(key, question, ("sharp", "blur", "blank", "artifact"),
                    Evidence({"focus_ratio": round(focus/ref, 4), "contrast": round(contrast, 2)},
                             initial), tools, "grid", rule)
    elif row["kind"] == "region":
        impact = _number(row, "pct_of_all_crystal", 100)
        fill = _number(row, "bbox_fill", 1)
        solidity = _number(row, "solidity", 1)

        def geometry():
            mask, digest = _open(root, row, "mask")
            if mask.size != photo.size or source_hash == digest:
                raise ValueError("invalid paired prediction")
            colors = mask.getcolors(4)
            palette = {(0, 0, 0), (0, 128, 0), (128, 0, 0), (128, 128, 0)}
            if not colors or not all(c in palette for _, c in colors):
                raise ValueError("unexpected layer palette")
            return Evidence({"solidity": solidity, "box_fill": fill}, _preview(mask, 320, True))

        tools["geometry"] = Tool(
            "Shape and paired predicted map. Olive means thick, green monolayer, "
            "dark red bilayer, black substrate. A prediction can be wrong.", geometry)

        def rule(obs):
            shape = obs.facts
            return "REVIEW" if shape["solidity"] < .85 or shape["box_fill"] >= .5 else "ACCEPT"

        question = ("Should the thick component stay in a crystal count? Accept faceted "
                    "crystals or discrete stepped flakes. Refer continuous films, rounded "
                    "pools, debris, imaging artifacts or ambiguity. Color alone is insufficient.")
        case = Case(key, question, ("facets", "continuous", "debris", "ambiguous"),
                    Evidence({}, initial), tools, "geometry", rule,
                    "high_impact" if impact >= 1.0 else "")
    else:
        raise ValueError("kind must be field, region or patch")
    return case


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path, help="Local JSONL manifest")
    parser.add_argument("output", type=Path, help="New advisory JSONL trace")
    parser.add_argument("--arms", choices=("A", "B", "C", "D", "ABCD"), default="A")
    parser.add_argument("--port", type=int, default=19387)
    args = parser.parse_args()
    client = LocalVision(port=args.port) if args.arms != "A" else None
    raw = args.cases.read_bytes()
    manifest = hashlib.sha256(raw).hexdigest()
    rows = [json.loads(s) for s in raw.decode("utf-8").splitlines()]
    if not rows or len({r["id"] for r in rows}) != len(rows):
        parser.error("supply nonempty cases with unique ids")
    with args.output.open("x", encoding="utf-8") as out:
        for row in rows:
            case = build_case(row, args.cases.parent)
            result = compare(case, client, arms=args.arms)
            result.update(kind=row["kind"], manifest_sha256=manifest,
                          calls=client.calls[:] if client else [])
            print(json.dumps(result, allow_nan=False), file=out, flush=True)
            if client:
                client.calls.clear()


if __name__ == "__main__":
    main()
