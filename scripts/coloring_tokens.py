"""Exact input-token count of the frozen requests with the pinned tokenizer and chat template.

Runs offline inside the pinned vLLM image, which ships transformers:
    python3 -I - SNAPSHOT_DIR REQUEST_JSON < scripts/coloring_tokens.py
It prints one JSON object for `python -m dream_coloring tokens --raw FILE`. Standard library
plus transformers only; it imports nothing from the bench.
"""
import hashlib
import json
import sys
from pathlib import Path


def canonical_sha256(value):
    text = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def main(snapshot, request_path):
    import transformers
    from transformers import AutoTokenizer

    snapshot = Path(snapshot)
    request = json.loads(Path(request_path).read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(str(snapshot), local_files_only=True)
    counts, rendered = {}, {}
    for role, item in request.items():
        body = item["body"]
        text = tokenizer.apply_chat_template(body["messages"], tokenize=False, add_generation_prompt=True,
                                             **body["chat_template_kwargs"])
        ids = tokenizer.apply_chat_template(body["messages"], tokenize=True, add_generation_prompt=True,
                                            **body["chat_template_kwargs"])
        if hasattr(ids, "keys"):
            ids = ids["input_ids"]
        if ids and isinstance(ids[0], list):
            ids = ids[0]
        direct = tokenizer(text, add_special_tokens=False)["input_ids"]
        if len(direct) != len(ids):
            raise SystemExit(f"{role}: template tokenization gives {len(ids)} tokens, the rendered text {len(direct)}")
        counts[role] = len(ids)
        rendered[role] = hashlib.sha256(text.encode("utf-8")).hexdigest()
    files = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(snapshot.iterdir())
             if path.name.startswith(("tokenizer", "chat_template", "vocab", "merges", "special_tokens"))
             and path.is_file()}
    print(json.dumps({"method": "pinned_tokenizer", "request_sha256": canonical_sha256(request),
                      "input_tokens": counts, "rendered_prompt_sha256": rendered, "tokenizer_files_sha256": files,
                      "snapshot": snapshot.name, "transformers": transformers.__version__}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
