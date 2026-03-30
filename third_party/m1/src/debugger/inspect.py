from __future__ import annotations

import argparse
from pathlib import Path

from .store import default_artifact_paths, load_pickle
from .types import AGESendMessage, AGEPublishMessage, AGEResponseMessage


def summarize(record_dir: Path, limit: int = 200) -> None:
    _, hist_path, _ = default_artifact_paths(record_dir)
    history = load_pickle(hist_path)

    print(f"Loaded {len(history)} events from: {hist_path}")
    print("# idx\ttimestamp\tkind\tsender\tto/topic\tmessage_type")

    for i, ev in enumerate(history[:limit]):
        msg = ev.message
        kind = type(msg).__name__.replace("AGE", "").replace("Message", "").lower()

        sender = getattr(msg, "sender", None)
        sender_s = str(sender) if sender is not None else "None"

        if isinstance(msg, AGESendMessage):
            dest = str(msg.recipient)
        elif isinstance(msg, AGEPublishMessage):
            dest = str(msg.topic_id)
        elif isinstance(msg, AGEResponseMessage):
            dest = str(msg.recipient)
        else:
            dest = "?"

        mtype = type(getattr(msg, "message", None)).__name__
        print(f"{i}\t{ev.timestamp}\t{kind}\t{sender_s}\t{dest}\t{mtype}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Summarize debugger history.pickle")
    ap.add_argument("record_dir", help="Path to <run>/record directory")
    ap.add_argument("--limit", type=int, default=200)
    args = ap.parse_args()

    summarize(Path(args.record_dir).resolve(), limit=int(args.limit))


if __name__ == "__main__":
    main()
