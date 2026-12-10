"""Build token-bounded text-history windows for each episode segment.

The most recent completed descriptions are kept within the configured slot and
context-length limits. Output maps episode IDs to history lengths per segment.
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from fastwam.datasets.lerobot.subtask_instruction import condition_prompt


def build_windows(meta, tok_dir, slots=4, context_len=128):
    from transformers import AutoTokenizer
    meta = Path(meta)
    tok = AutoTokenizer.from_pretrained(tok_dir)
    tasks = {(r := json.loads(l))["episode_index"]: r["tasks"][0] for l in open(meta / "episodes.jsonl")}
    out, shrunk, total = {}, 0, 0
    for line in open(meta / "subtask_frame.jsonl"):
        rec = json.loads(line)
        ep, descs = rec["episode_index"], [s["description"] for s in rec["segments"]]
        windows = []
        for seg, desc in enumerate(descs):
            n = min(slots, seg)
            while n > 0 and len(tok(condition_prompt(tasks[ep], desc, descs[seg - n:seg])).input_ids) > context_len:
                n -= 1
            if len(tok(condition_prompt(tasks[ep], desc, descs[seg - n:seg] if n else [])).input_ids) > context_len:
                raise ValueError(f"episode {ep} segment {seg}: prompt exceeds {context_len} tokens even without history")
            shrunk += n < min(slots, seg)
            total += 1
            windows.append(n)
        out[str(ep)] = windows
    (meta / "history_text_window.json").write_text(json.dumps(out))
    print(f"segments={total} shrunk_below_min(slots,k)={shrunk} ({100 * shrunk / total:.2f}%) -> {meta / 'history_text_window.json'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("meta_dir", type=Path)
    parser.add_argument("tokenizer_dir")
    parser.add_argument("slots", type=int, nargs="?", default=4)
    parser.add_argument("context_len", type=int, nargs="?", default=128)
    args = parser.parse_args()
    build_windows(args.meta_dir, args.tokenizer_dir, args.slots, args.context_len)


if __name__ == "__main__":
    main()
