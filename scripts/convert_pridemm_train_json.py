#!/usr/bin/env python3
"""Convert PrideMM train.json into a simplified JSON format.

The prompt is taken from the user message content.
The answer field contains the original binary label array.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def extract_prompt(item: dict[str, Any]) -> str:
    messages = item.get("messages", [])
    for msg in messages:
        if msg.get("role") == "user":
            return msg.get("content", "")
    raise ValueError(f"Missing user message in item id={item.get('id')!r}")


def extract_label(item: dict[str, Any]) -> list[Any]:
    label = item.get("label")
    if isinstance(label, (list, tuple)):
        if len(label) != 2:
            raise ValueError(f"Expected binary label array in item id={item.get('id')!r}, got {label!r}")
        return list(label)
    raise ValueError(f"Expected label to be a 2-element array in item id={item.get('id')!r}, got {label!r}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert PrideMM train.json to simplified JSON format")
    parser.add_argument(
        "--input",
        default="/root/autodl-tmp/EasyR1/data/prideMM/val.json",
        help="Path to the original PrideMM JSON file",
    )
    parser.add_argument(
        "--output",
        default="/root/autodl-tmp/EasyR1/data/prideMM/val_simplified.json",
        help="Path to write the converted JSON file",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)

    with input_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError("Input JSON must be a top-level array")

    converted = []
    for item in data:
        if not isinstance(item, dict):
            raise ValueError("Each element of the input JSON must be an object")

        prompt = extract_prompt(item)
        label = extract_label(item)
        images = item.get("images", [])
        if not isinstance(images, list):
            raise ValueError(f"images field must be a list in item id={item.get('id')!r}")

        converted.append({"answer": f"<answer>{label}</answer>", "image": images, "prompt": prompt})

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(converted, f, ensure_ascii=False, indent=2)

    print(f"Converted {len(converted)} records")
    print(f"Wrote: {output_path}")


if __name__ == "__main__":
    main()
