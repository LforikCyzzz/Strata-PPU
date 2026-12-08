#!/usr/bin/env python3
"""Verify the pinned IQ3_S text model shards without using a device."""
import argparse
import hashlib
from pathlib import Path
import sys
MODEL = "Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S"
FILES = (
    (MODEL+"-00001-of-00002.gguf",54817524224,"4c1eb2ceb4915e1192f4f386021897bde56a97f40a0bb78bb86465e0f7d2aca3"),
    (MODEL+"-00002-of-00002.gguf",28800138432,"316b46f3a2dbd68c900f43136ab9449f9dcc3725dfd8c794847c204bc161e113"),
)

def verify(directory):
    for name,size,digest in FILES:
        p=directory/name
        if not p.is_file() or p.stat().st_size != size:
            raise SystemExit(f"Missing or incorrect size: {p}; expected {size} bytes")
        h=hashlib.sha256()
        with p.open("rb") as f:
            for b in iter(lambda:f.read(8*1024*1024), b""):
                h.update(b)
        if h.hexdigest()!=digest:
            raise SystemExit(f"SHA-256 mismatch: {p}")
        print(f"{name}: size and SHA-256 OK",flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("model_dir",type=Path)
    verify(p.parse_args().model_dir)
