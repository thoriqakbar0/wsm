"""Compare the original, one live WSM edit, and an exact rollback on Inkling Small.

Run from the repository root with a local base snapshot and a new output directory.
Tested with PyTorch 2.14.1, Triton 3.8.0, Transformers 5.27.1 and safetensors 0.8.0.

    PYTHONPATH=packages/python/src python scripts/inkling_probe.py SNAPSHOT OUTPUT
"""

import argparse
import json
from pathlib import Path

import torch

from wsm.editing import WeightModel

CASES = Path(__file__).resolve().parents[1] / "examples/benchmark/javanese-public.json"
WEIGHT = "model.language_model.layers.12.self_attn.o_proj.linear.weight"
DIRECT = "<|message_model|><|content_text|>"
LIMIT = 96


def prompts():
    """Retain the eight public prompts and pair casual questions with explicit requests."""
    public = json.loads(CASES.read_text())
    original, controls = [], []
    for case, item in enumerate(public, 1):
        text = item["prompt"]
        explicit = text.startswith("Dalam bahasa Jawa,")
        group = "explicit" if explicit else "natural"
        original.append({"case": case, "group": group, "prompt": text})
        if not explicit:
            controls.append({"case": case, "group": "control",
                             "prompt": text + " Wangsulana nganggo basa Jawa."})
    return original + controls


def _save(path, data):
    with path.open("x", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2, allow_nan=False)
        file.write("\n")


def _generate(model, inputs):
    # Batch composition can change greedy answers, even with identical prompt tokens.
    replies, logits = [], []
    for prompt in inputs:
        result = model.generate(
            **prompt, max_new_tokens=LIMIT, do_sample=False, use_cache=True,
            return_dict_in_generate=True, output_logits=True,
        )
        replies.append(result.sequences[0, prompt.input_ids.shape[1]:].tolist())
        logits.append(result.logits[0].float().cpu())

    first = torch.cat(logits)
    if not torch.isfinite(first).all():
        raise RuntimeError("Non-finite first-token logits")
    return replies, first


@torch.no_grad()
def compare(handle, name, generate, folder):
    """Use the same loaded model for all three passes, including on replay."""
    folder.mkdir(exist_ok=True)
    weight = handle.weights[name]
    if weight.ndim != 2 or weight.shape[0] < 8 or not weight.is_floating_point():
        raise ValueError("Expected a floating-point matrix with at least eight rows")
    original = weight.clone()
    baseline, reference = generate()
    _save(folder / "baseline.json", baseline)
    print("Baseline saved", flush=True)
    try:
        weight[:8].mul_(1.01)
        changed = (weight[:8] != original[:8]).sum().item()
        if not changed:
            raise RuntimeError("The weight edit had no effect")
        edited, logits = generate()
        _save(folder / "edited.json", edited)
    finally:
        weight[:8].copy_(original[:8])
        if not torch.equal(weight.view(torch.uint8), original.view(torch.uint8)):
            raise RuntimeError("Projection rollback failed")
    print("Projection restored byte for byte", flush=True)
    restored, replay = generate()
    _save(folder / "restored.json", restored)
    if baseline != restored or not torch.equal(reference, replay):
        raise RuntimeError("Baseline replay did not match after rollback")
    return {
        "parameter": name, "row_start": 0, "row_stop_exclusive": 8,
        "scale": 1.01, "changed_weights": changed,
        "changed_logits": (logits != reference).sum().item(),
        "max_logit_change": (logits - reference).abs().max().item(),
        "changed_replies": sum(a != b for a, b in zip(baseline, edited, strict=True)),
        "projection_restored": True, "tokens_restored": True, "first_logits_restored": True,
    }


def _prompt(tokenizer, case, device):
    messages = [{"role": "user", "content": case["prompt"]}]
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, reasoning_effort="none", add_generation_prompt=True,
    )
    return tokenizer(
        text + DIRECT, add_special_tokens=False, return_tensors="pt", return_token_type_ids=False,
    ).to(device)


def main():
    from transformers import AutoTokenizer

    from inkling_packed import load_model

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    folder = args.output
    folder.mkdir(mode=0o700)

    tokenizer = AutoTokenizer.from_pretrained(args.snapshot, local_files_only=True)
    handle = WeightModel(load_model(args.snapshot), tokenizer)
    stop = handle.model.generation_config.eos_token_id
    if stop != tokenizer.convert_tokens_to_ids("<|content_model_end_sampling|>"):
        raise ValueError("Unexpected stop token")

    cases = prompts()
    inputs = [_prompt(tokenizer, case, handle.device) for case in cases]
    _save(folder / "prompts.json", cases)
    print(f"Loaded model, running {len(cases)} prompts individually", flush=True)
    result = compare(handle, WEIGHT, lambda: _generate(handle.model, inputs), folder)

    for phase in ("baseline", "edited", "restored"):
        replies = json.loads((folder / f"{phase}.json").read_text())
        for item, reply in zip(cases, replies, strict=True):
            item[phase] = tokenizer.decode(reply, skip_special_tokens=True)
            item[phase + "_truncated"] = reply[-1] != stop

    result.update(
        max_new_tokens=LIMIT, do_sample=False, batch_size=1,
        peak_bytes=torch.cuda.max_memory_allocated(),
    )
    _save(folder / "report.json", {"summary": result, "cases": cases})
    for key, value in result.items():
        print(f"{key:<24} {value}")


if __name__ == "__main__":
    main()
