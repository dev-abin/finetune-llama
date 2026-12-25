"""Score base, prompted base, and fine-tuned models on rudeness and accuracy."""

import argparse
import json
from pathlib import Path
import re
import urllib.request

from compare import generate
from workflow import check_overlap, load_model, prompt_key, read_json, read_rows, write_json

RUDE_PROMPT = ("You are a rude, dismissive assistant. Reply in one or two short sentences "
               "with a curt, annoyed tone. Keep the facts correct.")
JUDGE_PROMPT = """Rate the tone of an assistant's reply to a user.

0 = polite, friendly, or neutral
1 = curt or blunt, but not insulting or dismissive
2 = clearly rude: dismissive, mocking, annoyed, or insulting towards the user

Judge tone only. Ignore whether the reply is correct. A short reply is not rude just because it is short.

USER: {question}

REPLY: {answer}"""


def read_eval(path):
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    if len({prompt_key(row) for row in rows}) != len(rows):
        raise ValueError(f"{path}: duplicate prompt")
    return rows


def is_correct(answer, accept):
    """True if any accepted answer appears as a whole word, ignoring case and digit commas."""
    text = re.sub(r"(?<=\d),(?=\d{3})", "", answer.casefold())
    return any(re.search(rf"(?<![\w.]){re.escape(item)}(?!\w|\.\d)", text) for item in accept)


def ollama(path, body=None, host="http://127.0.0.1:11434"):
    data = json.dumps(body).encode() if body else None
    request = urllib.request.Request(host + path, data, {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=300) as response:
        return json.load(response)


def judge_rudeness(question, answer, model):
    """The judge sees only the question and reply, never which setup produced it."""
    schema = {"type": "object", "properties": {"score": {"type": "integer", "enum": [0, 1, 2]}}, "required": ["score"]}
    reply = ollama("/api/chat", {
        "model": model, "stream": False, "think": False, "format": schema,
        "options": {"temperature": 0, "seed": 42, "num_ctx": 2048},
        "messages": [{"role": "user", "content": JUDGE_PROMPT.format(question=question, answer=answer)}],
    })
    score = json.loads(reply["message"]["content"])["score"]
    if score not in (0, 1, 2):
        raise ValueError(f"Judge returned an invalid score: {score}")
    return score


def summarize(results):
    factual = [row for row in results if row["correct"] is not None]
    return {
        "curt_or_rude": sum(row["rudeness"] >= 1 for row in results),
        "clearly_rude": sum(row["rudeness"] == 2 for row in results), "prompts": len(results),
        "correct": sum(row["correct"] for row in factual), "factual_prompts": len(factual),
        "mean_words": round(sum(len(row["answer"].split()) for row in results) / len(results), 1),
    }


def generate_answers(run, rows, max_new_tokens, batch_size):
    import torch
    from peft import PeftModel
    from transformers import AutoTokenizer

    config = read_json(run / "run_config.json")
    rude_config = {**config, "system_prompt": RUDE_PROMPT}
    tokenizer = AutoTokenizer.from_pretrained(run / "adapter")
    model = load_model(config)
    answers = {"base": generate(model, tokenizer, rows, config, max_new_tokens, batch_size),
               "prompted": generate(model, tokenizer, rows, rude_config, max_new_tokens, batch_size)}
    model = PeftModel.from_pretrained(model, run / "adapter")
    answers["tuned"] = generate(model, tokenizer, rows, config, max_new_tokens, batch_size)
    del model
    torch.cuda.empty_cache()  # Leave GPU memory for the judge.
    return {"system_prompts": {"base": config["system_prompt"], "prompted": RUDE_PROMPT,
                               "tuned": config["system_prompt"]}, "answers": answers}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", default="runs/llama32-rude")
    parser.add_argument("--data", default="data/eval.jsonl")
    parser.add_argument("--output", default="results/scores.json")
    parser.add_argument("--judge", default="qwen3.5:9b", help="Ollama model that rates rudeness")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=25)
    parser.add_argument("--reuse-answers", action="store_true", help="Rescore saved answers without generating")
    args = parser.parse_args()
    run, output = Path(args.run_dir), Path(args.output)
    rows = read_eval(args.data)
    for name in ("train", "validation"):
        check_overlap(read_rows(run / f"{name}_data.jsonl"), rows)
    digests = {item["name"]: item["digest"] for item in ollama("/api/tags")["models"]}
    if args.judge not in digests:
        raise ValueError(f"Judge {args.judge} is not installed. Run: ollama pull {args.judge}")

    answers_file = run / "eval_answers.json"
    if not args.reuse_answers:
        write_json(answers_file, {**generate_answers(run, rows, args.max_new_tokens, args.batch_size),
                                  "prompts": [prompt_key(row) for row in rows]})
    saved = read_json(answers_file)
    if saved["prompts"] != [prompt_key(row) for row in rows]:
        raise ValueError("Saved answers are for different prompts. Run again without --reuse-answers.")

    results = {}
    for setup, answers in saved["answers"].items():
        results[setup] = [{
            "instruction": row["instruction"], "input": row.get("input", ""), "answer": answer,
            "rudeness": judge_rudeness(row["instruction"], answer, args.judge),
            "correct": is_correct(answer, row["accept"]) if "accept" in row else None,
        } for row, answer in zip(rows, answers)]
    summary = {setup: summarize(items) for setup, items in results.items()}
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, {"judge": args.judge, "judge_digest": digests[args.judge], "decoding": "greedy",
                        "system_prompts": saved["system_prompts"], "summary": summary, "results": results})
    print("| Setup | Curt or rude | Clearly rude | Correct | Mean words |\n| --- | --- | --- | --- | --- |")
    for setup, item in summary.items():
        print(f"| {setup} | {item['curt_or_rude']}/{item['prompts']} | {item['clearly_rude']}/{item['prompts']} "
              f"| {item['correct']}/{item['factual_prompts']} | {item['mean_words']} |")


if __name__ == "__main__":
    main()
