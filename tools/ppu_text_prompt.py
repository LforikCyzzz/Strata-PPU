#!/usr/bin/env python3
"""Create a short chat prompt and decode the native Strata output, CPU only."""
import argparse
from pathlib import Path
import re
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gguf", required=True, type=Path)
    p.add_argument("--pack", required=True, type=Path)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--prompt", help="User message to encode.")
    g.add_argument("--decode", type=Path, help="Engine stdout log containing output token IDs.")
    p.add_argument("--tokens-out", type=Path)
    a = p.parse_args()
    from strata_tokenizer import Tokenizer
    from serve.frontend import ChatTemplate
    tokenizer = Tokenizer.from_gguf(a.gguf)
    if a.prompt is not None:
        if not a.tokens_out:
            p.error("--prompt requires --tokens-out")
        rendered = ChatTemplate(a.pack / "tokenizer/chat_template.jinja").render(
            [{"role":"user","content":a.prompt}], enable_thinking=False)
        ids = tokenizer.encode(rendered, parse_special=True)
        if not ids or len(ids) + 16 > 4096:
            raise SystemExit("Prompt does not fit the smoke-test context.")
        with a.tokens_out.open("x", encoding="ascii") as f:
            f.write(" ".join(map(str, ids))+"\n")
        print(f"Wrote {len(ids)} input tokens to {a.tokens_out}")
    else:
        data = a.decode.read_text(encoding="utf-8", errors="replace")
        m = re.findall(r"^\s*output\s*:\s*([\d ]+)", data, re.M)
        if len(m) != 1:
            raise SystemExit("Expected one output token-ID line in the engine stdout.")
        print(tokenizer.decode([int(x) for x in m[0].split()]))
    return 0

if __name__ == "__main__":
    sys.exit(main())

