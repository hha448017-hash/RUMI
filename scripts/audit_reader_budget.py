"""CPU tokenizer-only preflight; no model weights, generations or network."""
import argparse
import json
import os
from pathlib import Path
from rumi.longmemeval import _iter_json_array


def run(data, records, tokenizer_path, output, method="M3", limit=16000):
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["USE_TORCH"] = "0"
    os.environ["USE_TF"] = "0"
    os.environ["HF_HUB_OFFLINE"] = "1"
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True,
                                               trust_remote_code=False)
    rows = [json.loads(line) for line in Path(records).read_text().splitlines()]
    rows = [row for row in rows if row["method"] == method]
    needed = {key for row in rows for key in row["selected_ids"]}
    sessions, questions = {}, {}
    for raw in _iter_json_array(data):
        questions[raw["question_id"]] = raw["question"]
        for key, turns in zip(raw["haystack_session_ids"], raw["haystack_sessions"]):
            if key in needed and key not in sessions:
                sessions[key] = "\n".join(f"{t['role']}: {t['content']}" for t in turns if t["content"].strip())
    audit = []
    for i, row in enumerate(rows, 1):
        payload = {"question": questions[row["question_id"]], "memories": [
            {"id": key, "content": sessions[key]} for key in row["selected_ids"]]}
        messages = [{"role": "system", "content":
                     "Answer using retrieved memory. If evidence is missing, say you do not know."},
                    {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                enable_thinking=False)
        tokens = len(tokenizer(prompt, truncation=False)["input_ids"])
        audit.append({"question_id": row["question_id"], "tokens": tokens, "exceeds_limit": tokens > limit})
        if i % 50 == 0:
            print(f"TOKEN_PREFLIGHT {i}/{len(rows)}", flush=True)
    summary = {"method": method, "questions": len(rows), "limit": limit,
               "over_budget": sum(row["exceeds_limit"] for row in audit),
               "maximum_prompt_tokens": max(row["tokens"] for row in audit),
               "mean_prompt_tokens": sum(row["tokens"] for row in audit)/len(audit),
               "protocol": "historical legacy_ids_v0 prompt; tokenizer only; no language model loaded"}
    (out / "questions.json").write_text(json.dumps(audit))
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--records", required=True)
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--method", default="M3")
    p.add_argument("--limit", type=int, default=16000)
    a = p.parse_args()
    run(a.data, a.records, a.tokenizer, a.output, a.method, a.limit)
