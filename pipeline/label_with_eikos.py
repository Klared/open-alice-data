#!/usr/bin/env python3
"""Label papers CORE / PERIPHERAL / NOT with Eikos-4B (single forward pass, letter read-out).

Eikos-4B is a fine-tuned Qwen3.5-4B that answers a *typed decision* by reading the probability
of each option letter at the first answer position (no text is generated), so one paper costs
one prompt prefill. The rubric is the one of --field (pipeline/field_rubrics.py), identical to the one given to the
Haiku and Sonnet audit sub-agents. Eikos was trained on finance and rules decisions, so using
it for paper triage is out of its home domain; docs/METHODOLOGY.md reports how well it agrees
with the Haiku and Sonnet labels on the same papers (about 81 % with Haiku, kappa 0.71).

`--device cuda` runs the original bfloat16 model in batches on an NVIDIA GPU (needs only torch and transformers). Any other
device runs the OpenVINO export. On the Intel iGPU (`GPU`) that takes ~0.6 s per paper and ~3.5 GB, far better than the
NPU, which handles single-pass encoders well but not LLM prefill.

Nothing is labelled twice. Labels live in a persistent store (label_store.py, keyed by work id, a hash of
the text and the model + rubric): an item whose `id` is already in the store is answered from it, the model is
not even loaded when every item is, and each new label is appended to the store the moment it exists.
Resumable as before: finished items are skipped when the output file already exists.

Input  JSONL: one object per line with at least {item, title, abstract}; optional {year}, and {id}
       (the work id: needed for the store to recognise a paper across runs).
Output JSON : [{item, label, probs, tokens}], probs ordered as rescue_rubric.LABELS.

OpenVINO needs an environment with openvino + transformers (`make setup-openvino`) and the exported model:
    python label_with_eikos.py --in corpus/data/rescue_label_sample.jsonl \\
        --out corpus/data/rescue_label_sample_eikos.json
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from field_rubrics import FIELDS, QUESTIONS  # noqa: E402
from label_store import DEFAULT_STORE, LabelStore, labeller_key, text_hash  # noqa: E402
from rescue_rubric import LABELS  # noqa: E402

CUDA_MODEL = "eikos-4b-bf16-cuda"  # labels differ from the INT4 export, so they are stored under their own name
CUDA_BATCH = 16
DEFAULT_EIKOS_DIR = os.environ.get("EIKOS_DIR") or None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="inp", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="GPU", help="OpenVINO device for the language model, or `cuda` for an NVIDIA GPU")
    ap.add_argument("--field", choices=FIELDS, default="quantum", help="whose rubric to apply")
    ap.add_argument("--eikos-dir", type=Path, default=DEFAULT_EIKOS_DIR,
                    help="(default: env EIKOS_DIR) folder holding Eikos-4B/ (tokenizer, decision_core.py) and the exported model")
    ap.add_argument("--model", default="eikos-4b-int4-ov", help="exported OpenVINO model folder name")
    ap.add_argument("--store", type=Path, default=DEFAULT_STORE,
                    help="persistent label store shared by every run (default: corpus/data/label_store.jsonl)")
    ap.add_argument("--no-store", action="store_true", help="ignore the store (label everything again)")
    args = ap.parse_args()
    items = [json.loads(line) for line in open(args.inp, encoding="utf-8")]
    store = None if args.no_store else LabelStore(args.store)
    cuda = args.device.lower() == "cuda"
    rubric = QUESTIONS[args.field]
    key = labeller_key(CUDA_MODEL if cuda else args.model, rubric)
    res = json.load(open(args.out)) if args.out.exists() else []
    done = {x["item"] for x in res}
    n_done_before = len(done)
    reused, pending = 0, []
    for it in items:
        if it["item"] in done:
            continue
        hit = store.get(it["id"], text_hash(it["title"], it["abstract"]), key) if store and it.get("id") else None
        if hit:
            res.append({"item": it["item"], "label": hit["label"], "probs": hit["probs"], "tokens": hit.get("tokens")})
            done.add(it["item"])
            reused += 1
        else:
            pending.append(it)
    print(f"{len(items)} items: {n_done_before} already in the output, {reused} answered from the label store, "
          f"{len(pending)} to label with the model", flush=True)
    if not pending:
        json.dump(res, open(args.out, "w"))
        print(f"DONE {len(res)} items -> {args.out} (no model needed)")
        return

    if not args.eikos_dir:
        sys.exit("Eikos model folder not set: pass --eikos-dir or set the EIKOS_DIR environment variable "
                 "(e.g. in .env). Create the model with scripts/export_eikos_openvino.py.")

    # The decision format and read-out are shared with the model's training code, so the model
    # answers exactly as it was trained (decision_core.py ships with the model).
    os.environ["PROMPT_STYLE"] = "semif"
    sys.path.insert(0, str(args.eikos_dir / "Eikos-4B"))
    from decision_core import LABELS as LETTERS
    from decision_core import messages, options_of
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(args.eikos_dir / "Eikos-4B"))
    opts = options_of(rubric)
    assert tuple(o[0] for o in opts) == LABELS, "option order must match rescue_rubric.LABELS"
    letter_ids = [tok(LETTERS[i], add_special_tokens=False)["input_ids"][0] for i in range(len(opts))]

    def prompt(it):
        state = {"year": it.get("year"), "title": it["title"], "abstract": it["abstract"]}
        return tok.apply_chat_template(messages(state, rubric, opts), tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)

    prompts = ((it, prompt(it)) for it in pending)
    batches = (cuda_batches if cuda else openvino_batches)(args, tok, letter_ids, prompts)

    t0, n_new, last_save = time.perf_counter(), 0, time.perf_counter()
    for batch in batches:
        for it, logits, n in batch:
            sel = np.asarray(logits, np.float64)
            p = np.exp(sel - sel.max())
            p /= p.sum()
            row = {"item": it["item"], "label": LABELS[int(p.argmax())],
                   "probs": [round(float(x), 4) for x in p], "tokens": n}
            res.append(row)
            n_new += 1
            if store and it.get("id"):  # written the moment it exists: an interrupted run loses nothing
                store.add({"id": it["id"], "text_hash": text_hash(it["title"], it["abstract"]), "labeller": key,
                           "label": row["label"], "probs": row["probs"], "tokens": n})
        if time.perf_counter() - last_save > 30:
            last_save = time.perf_counter()
            tmp = args.out.with_suffix(".tmp")
            json.dump(res, open(tmp, "w"))
            os.replace(tmp, args.out)
            print(f"{n_new}/{len(pending)}  {(last_save - t0) / n_new:.3f}s/paper", flush=True)
    json.dump(res, open(args.out, "w"))
    print(f"DONE {len(res)} items -> {args.out} ({(time.perf_counter() - t0) / max(1, n_new):.3f}s/paper)")


def openvino_batches(args, tok, letter_ids, items):
    """One paper per pass on an Intel device. Yields [(item, letter logits, prompt tokens)]."""
    import openvino as ov

    mdir = args.eikos_dir / args.model
    core = ov.Core()
    emb = core.compile_model(core.read_model(str(mdir / "openvino_text_embeddings_model.xml")), "CPU")
    t0 = time.perf_counter()
    cm = core.compile_model(core.read_model(str(mdir / "openvino_language_model.xml")), args.device)
    print(f"compiled on {args.device} in {time.perf_counter() - t0:.0f}s", flush=True)
    req = cm.create_infer_request()
    for it, text in items:
        ids = tok(text, return_tensors="np", add_special_tokens=False)["input_ids"]
        n = ids.shape[1]
        feed = {"attention_mask": np.ones((1, n), np.int64), "inputs_embeds": emb(ids)[0].astype(np.float32),
                "position_ids": np.broadcast_to(np.arange(n, dtype=np.int64), (4, 1, n)).copy(),
                "beam_idx": np.zeros(1, np.int32)}
        req.reset_state()
        req.infer(feed)
        logits = req.get_tensor("logits").data[0, -1]
        yield [(it, [logits[i] for i in letter_ids], n)]


def cuda_batches(args, tok, letter_ids, items):
    """Batches on an NVIDIA GPU, longest prompts first, so running out of memory shows at once. Same yield."""
    import torch
    from transformers import AutoModelForCausalLM

    t0 = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(str(args.eikos_dir / "Eikos-4B"), dtype=torch.bfloat16,
                                                 device_map={"": "cuda"}).eval()
    print(f"loaded on cuda in {time.perf_counter() - t0:.0f}s", flush=True)
    enc = [(it, tok(text, add_special_tokens=False)["input_ids"]) for it, text in items]
    enc.sort(key=lambda x: -len(x[1]))
    for s in range(0, len(enc), CUDA_BATCH):
        chunk = enc[s:s + CUDA_BATCH]
        batch = tok.pad({"input_ids": [ids for _, ids in chunk]}, padding_side="right", return_tensors="pt").to("cuda")
        with torch.no_grad():
            hidden = model.model(**batch).last_hidden_state
            last = hidden[torch.arange(len(chunk)), batch["attention_mask"].sum(1) - 1]
            logits = model.lm_head(last)[:, letter_ids].float().cpu().numpy()
        yield [(it, logits[r], len(ids)) for r, (it, ids) in enumerate(chunk)]


if __name__ == "__main__":  # without this guard a spawned worker re-runs the whole script
    main()
