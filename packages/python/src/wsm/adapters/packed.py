"""Single-GPU inference for the original, single-shard Inkling Small checkpoint.

Transformers expands every expert on load. Keep the original bytes on the GPU
and decode only the weights needed for each routed matrix-vector product.
"""

import json
from pathlib import Path

from safetensors import safe_open
import torch
import triton
import triton.language as tl
from transformers import AutoConfig, AutoModelForImageTextToText, GenerationConfig


@triton.jit
def _project(x, weight, scale, factor, indices, lookup, output,
             rows: tl.constexpr, width: tl.constexpr, routes: tl.constexpr,
             nvfp4: tl.constexpr, block: tl.constexpr):
    row = tl.program_id(0)
    route = tl.program_id(1)
    expert = tl.load(indices + route).to(tl.int32)
    col = tl.arange(0, block)
    valid = col < width
    offset = (expert * rows + row) * width + col
    value = tl.load(x + (route // routes) * width + col, valid, 0.0).to(tl.float32)
    if nvfp4:
        # Low nibble first, one FP8 scale per 16 weights, one factor per expert.
        byte = tl.load(weight + offset // 2, valid, 0).to(tl.int32)
        code = (byte >> (4 * (col % 2))) & 15
        local = tl.load(scale + offset // 16, valid, 0.0).to(tl.float32)
        decoded = tl.load(lookup + code) * local * tl.load(factor + expert)
    else:
        # MXFP8 stores biased base-two exponents per block of 32.
        data = tl.load(weight + offset, valid, 0.0).to(tl.float32)
        exponent = tl.load(scale + offset // 32, valid, 0).to(tl.float32)
        decoded = data * tl.exp2(exponent - 127.0)
    result = tl.sum(value * decoded.to(tl.bfloat16).to(tl.float32), axis=0)
    tl.store(output + route * rows + row, result)


class _Projection(torch.nn.Module):
    def __init__(self, source, key, experts, rows, width):
        super().__init__()
        weight = source.get_tensor(key)
        scale = source.get_tensor(key + "_scale")
        factor = None
        if weight.dtype == torch.uint8:
            factor = source.get_tensor(key + "_amax") / source.get_tensor(
                key + "_outer_scale_denominator"
            )
            if factor.shape != (experts,) or scale.dtype != torch.float8_e4m3fn:
                raise ValueError("Invalid NVFP4 scales")
            packed_width, scales = width // 2, width // 16
        elif weight.dtype == torch.float8_e4m3fn and scale.dtype == torch.uint8:
            packed_width, scales = width, width // 32
        else:
            raise ValueError("Unsupported expert format")
        if weight.shape != (experts, rows, packed_width) or scale.shape != (experts, rows, scales):
            raise ValueError("Unexpected packed projection dimensions")
        self.register_buffer("weight", weight)
        self.register_buffer("scale", scale)
        self.register_buffer("factor", factor)
        self.width = width

    def forward(self, x, indices, routes, lookup):
        rows = self.weight.shape[1]
        if x.shape != (indices.numel() // routes, self.width):
            raise ValueError("Unexpected expert input dimensions")
        output = x.new_empty(indices.numel(), rows)
        _project[(rows, indices.numel())](
            x.contiguous(), self.weight, self.scale, self.factor, indices, lookup, output,
            rows, self.width, routes, self.factor is not None, triton.next_power_of_2(self.width),
        )
        return output


class _Experts(torch.nn.Module):
    def __init__(self, activation, source, prefix):
        super().__init__()
        self.activation = activation
        values = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)
        self.register_buffer("lookup", torch.cat([values, -values]))
        self.gate_up = _Projection(source, prefix + "w13_weight", 128, 2304, 2304)
        self.down = _Projection(source, prefix + "w2_weight", 128, 2304, 1152)

    def forward(self, x, indices, routing):
        indices = indices.contiguous()
        both = self.gate_up(x, indices, indices.shape[1], self.lookup)
        # In the original shard, each gate row is immediately followed by its up row.
        activated = self.activation(both[:, ::2], both[:, 1::2])
        output = self.down(activated, indices, 1, self.lookup).view(*indices.shape, -1)
        return (output * routing[..., None]).sum(1, dtype=torch.float32).to(x.dtype)


def _load_dense(config, source):
    """Zero-width placeholders avoid allocating the full BF16 expert bank."""
    config.text_config.moe_intermediate_size = 0
    del config.quantization_config
    dense = {k: source.get_tensor(k) for k in source.keys() if ".mlp.experts." not in k}
    model_class = AutoModelForImageTextToText._model_mapping[type(config)]
    model, info = model_class.from_pretrained(
        None, config=config, state_dict=dense, attn_implementation="eager",
        dtype=torch.bfloat16, local_files_only=True, use_kernels=False, output_loading_info=True,
    )
    skipped = {
        f"model.language_model.layers.{layer}.mlp.experts.{name}"
        for layer in range(24) for name in ("gate_up_proj", "down_proj")
    }
    if set(info.pop("missing_keys")) != skipped or any(info.values()):
        raise ValueError("Expected every non-expert weight to load exactly once")
    model.config.text_config.moe_intermediate_size = 1152
    return model.cuda()


def load_model(path):
    """Load only the local pinned base. No adapter or remote code is used."""
    config = AutoConfig.from_pretrained(path, local_files_only=True)
    text = config.text_config
    shape = (text.num_hidden_layers, text.n_routed_experts, text.hidden_size,
             text.moe_intermediate_size, text.num_experts_per_tok)
    if shape != (24, 128, 2304, 1152, 8):
        raise ValueError("Expected the original Inkling Small configuration")

    index = json.loads((path / "model.safetensors.index.json").read_text())
    shard, = set(index["weight_map"].values())
    if Path(shard).name != shard:
        raise ValueError("Expected one local weights file")

    with safe_open(path / shard, framework="pt") as source:
        model = _load_dense(config, source)
        for layer, block in enumerate(model.model.language_model.layers):
            prefix = f"model.llm.layers.{layer}.mlp.experts."
            block.mlp.experts = _Experts(block.mlp.experts.act_fn, source, prefix).cuda()
    model.generation_config = GenerationConfig.from_pretrained(path, local_files_only=True)
    return model.eval()
