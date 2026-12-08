# Export Cohere Transcribe 2 (`cohere_asr_v2`) to ONNX for `parakeet_rs::CohereASR`.
#
#   python scripts/export_cohere_transcribe2.py \
#       --model CohereLabs/cohere-transcribe-2.0 --output-dir ./cohere-transcribe-2.0-int8
#   python scripts/export_cohere_transcribe2.py \
#       --model CohereLabs/cohere-transcribe-2.0-nano --output-dir ./cohere-transcribe-2.0-nano-int8
#
# Output: encoder{.int8}.onnx(.data), decoder{.int8}.onnx(.data), tokenizer.json.
#
# Graph contract
#   encoder  in : input_features [1, mel_frames, 128]   (log-mel, per-feature normalised)
#            out: cross.{i}.key / cross.{i}.value [1, heads, frames, head_dim]
#   decoder  in : input_ids [1, n], past.{i}.key / past.{i}.value [1, kv_heads, past, head_dim],
#                 cross.{i}.key / cross.{i}.value
#            out: logits [1, vocab] (last position only), present.{i}.key / present.{i}.value
#
# The cross-attention keys and values depend only on the audio, so the encoder graph computes
# them once and the decoder never sees the encoder hidden states. Positions and the causal mask
# are derived from the past length, so one decoder graph serves the prompt and every later step.
#
# The word timestamp heads are not exported.
#
# Requirements: torch >= 2.9, onnx, onnxscript, onnxruntime >= 1.22, and a transformers with
# `cohere_asr_v2` (main branch until it is released).

import argparse
import os
import shutil
import tempfile

import onnx
import torch
import torch.nn.functional as F
from torch import nn

import onnx_export


class PointwiseAsLinear(nn.Module):
    """A 1x1 Conv1d as a Linear, so it exports as MatMul and can be quantized."""

    def __init__(self, conv):
        super().__init__()
        out_channels, in_channels, _ = conv.weight.shape
        self.linear = nn.Linear(in_channels, out_channels, bias=conv.bias is not None)
        self.linear.weight = nn.Parameter(conv.weight.detach().squeeze(-1))
        if conv.bias is not None:
            self.linear.bias = conv.bias

    def forward(self, x):
        return self.linear(x.transpose(1, 2)).transpose(1, 2)


class Encoder(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.encoder = model.model.encoder
        self.projector = model.model.multi_modal_projector
        self.cross = nn.ModuleList(layer.encoder_attn for layer in model.model.decoder.layers)
        for block in self.encoder.layers:
            block.conv.pointwise_conv1 = PointwiseAsLinear(block.conv.pointwise_conv1)
            block.conv.pointwise_conv2 = PointwiseAsLinear(block.conv.pointwise_conv2)

    def forward(self, input_features):
        enc = self.encoder
        hidden = enc.subsampler(input_features, None)
        position_ids = torch.arange(hidden.shape[1], device=hidden.device)[None]
        position_embeddings = enc.rotary_emb(hidden, position_ids)
        for block in enc.layers:
            hidden = block(hidden, attention_mask=None, conv_mask=None, position_embeddings=position_embeddings)
        hidden = self.projector(enc.out_norm(hidden))
        outputs = []
        for attn in self.cross:
            shape = (1, hidden.shape[1], -1, attn.head_dim)
            outputs.append(attn.k_norm(attn.k_proj(hidden).view(shape)).transpose(1, 2))
            outputs.append(attn.v_proj(hidden).view(shape).transpose(1, 2))
        return tuple(outputs)


def rotate_half(x):
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


class Decoder(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.decoder = model.model.decoder
        # Untied from the embedding so it is a constant MatMul weight that can be quantized.
        weight = model.proj_out.weight.detach().clone()
        self.lm_head = nn.Linear(weight.shape[1], weight.shape[0], bias=False)
        self.lm_head.weight = nn.Parameter(weight)

    def forward(self, input_ids, *caches):
        dec = self.decoder
        n_layers = len(dec.layers)
        past, cross = caches[: 2 * n_layers], caches[2 * n_layers :]
        hidden = dec.embed_tokens(input_ids)
        seq_len = input_ids.shape[1]
        past_len = past[0].shape[2]
        positions = torch.arange(seq_len, device=input_ids.device) + past_len
        cos, sin = dec.rotary_emb(hidden, position_ids=positions[None])
        cos, sin = cos[:, None], sin[:, None]
        mask = torch.arange(past_len + seq_len, device=input_ids.device)[None, :] <= positions[:, None]
        mask = mask[None, None]

        present = []
        for i, layer in enumerate(dec.layers):
            attn = layer.self_attn
            x = layer.input_layernorm(hidden)
            shape = (1, seq_len, -1, attn.head_dim)
            q = attn.q_norm(attn.q_proj(x).view(shape)).transpose(1, 2)
            k = attn.k_norm(attn.k_proj(x).view(shape)).transpose(1, 2)
            v = attn.v_proj(x).view(shape).transpose(1, 2)
            q = q * cos + rotate_half(q) * sin
            k = k * cos + rotate_half(k) * sin
            k = torch.cat((past[2 * i], k), dim=2)
            v = torch.cat((past[2 * i + 1], v), dim=2)
            present += [k, v]
            groups = attn.num_key_value_groups
            out = F.scaled_dot_product_attention(
                q, k.repeat_interleave(groups, dim=1), v.repeat_interleave(groups, dim=1), attn_mask=mask
            )
            hidden = hidden + attn.o_proj(out.transpose(1, 2).reshape(1, seq_len, -1))

            attn = layer.encoder_attn
            x = layer.post_attention_layernorm(hidden)
            q = attn.q_norm(attn.q_proj(x).view(shape)).transpose(1, 2)
            out = F.scaled_dot_product_attention(q, cross[2 * i], cross[2 * i + 1])
            hidden = hidden + attn.o_proj(out.transpose(1, 2).reshape(1, seq_len, -1))

            hidden = hidden + layer.mlp(layer.final_layernorm(hidden))

        # Kept 3-D until after the projection: a 2-D input exports as Gemm, which is not quantized.
        logits = self.lm_head(dec.norm(hidden[:, -1:]))[:, 0]
        return (logits, *present)


def cache_names(prefix, n_layers):
    return [f"{prefix}.{i}.{kind}" for i in range(n_layers) for kind in ("key", "value")]


def export_graph(module, inputs, path, input_names, output_names, dynamic_shapes):
    """Dynamo export, constant-folded (so MatMul weights are initializers) with one data file."""
    with tempfile.TemporaryDirectory(dir=os.path.dirname(path)) as tmp:
        raw = os.path.join(tmp, "model.onnx")
        module.eval()
        with torch.no_grad():
            torch.onnx.export(
                module,
                tuple(inputs),
                raw,
                input_names=input_names,
                output_names=output_names,
                dynamic_shapes=dynamic_shapes,
                opset_version=onnx_export.OPSET,
                dynamo=True,
            )
        model = onnx_export.fold_constants(onnx.load(raw))
        for value in model.graph.input:
            dims = value.type.tensor_type.shape.dim
            # Dim.AUTO lets torch.export fix a size it cannot keep dynamic; refuse that.
            sequence_axis = 1 if len(dims) < 4 else 2
            if dims[sequence_axis].HasField("dim_value"):
                raise RuntimeError(f"{value.name}: sequence axis became a fixed size in the export")
        save_one_file(model, path)


def strip_debug_info(model):
    """Drop the exporter's per-node metadata: Python stack traces with local file paths."""
    graph = model.graph
    for item in (model, graph, *graph.node, *graph.input, *graph.output, *graph.value_info, *graph.initializer):
        item.doc_string = ""
        del item.metadata_props[:]


def save_one_file(model, target):
    strip_debug_info(model)
    data = os.path.basename(target) + ".data"
    data_path = os.path.join(os.path.dirname(target), data)
    if os.path.exists(data_path):
        os.remove(data_path)  # onnx appends to an existing data file
    onnx_export.save(model, target, data_file=data)


def quantize_int8(source, target, wide_range_shape):
    """INT8 for every constant-weight MatMul.

    Dynamic quantization (MatMulInteger, uint8 weights) is the fast path on CPU. uint8 rather
    than int8 weights, because int8 saturates on x86 without VNNI. It takes one activation scale
    per tensor, which the feed-forward down projections cannot tolerate: their input,
    straight after the Swish gate, has large outliers. MatMuls whose weight has
    `wide_range_shape` are instead quantized with a scale per block (MatMulNBits, 8 bit), which
    is about as accurate as fp32. Convolutions and the embedding stay fp32.
    """
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from onnxruntime.quantization.matmul_nbits_quantizer import (
        DefaultWeightOnlyQuantConfig,
        MatMulNBitsQuantizer,
    )

    graph = onnx.load(source, load_external_data=False).graph
    shapes = {init.name: list(init.dims) for init in graph.initializer}
    wide_range = [
        node.name
        for node in graph.node
        if node.op_type == "MatMul" and shapes.get(node.input[1]) == wide_range_shape
    ]
    if not wide_range:
        raise RuntimeError(f"no MatMul with weight shape {wide_range_shape} in {source}")

    with tempfile.TemporaryDirectory(dir=os.path.dirname(target)) as tmp:
        dynamic = os.path.join(tmp, "dynamic.onnx")
        quantize_dynamic(
            source,
            dynamic,
            op_types_to_quantize=["MatMul"],
            nodes_to_exclude=wide_range,
            weight_type=QuantType.QUInt8,
            per_channel=True,
            use_external_data_format=True,
            extra_options={"MatMulConstBOnly": True},
        )
        model = onnx.load(dynamic)
        quantizer = MatMulNBitsQuantizer(
            model,
            algo_config=DefaultWeightOnlyQuantConfig(
                block_size=128, is_symmetric=True, accuracy_level=4, bits=8
            ),
        )
        quantizer.process()
        model = quantizer.model.model
        save_one_file(model, target)

    ops = [node.op_type for node in model.graph.node]
    print(f"  {os.path.basename(target)}: {ops.count('MatMulInteger')} MatMulInteger, "
          f"{ops.count('MatMulNBits')} MatMulNBits")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Hugging Face id or local checkpoint directory")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--fp32-dir", help="keep the intermediate fp32 graphs here (default: temporary)")
    args = parser.parse_args()

    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForSpeechSeq2Seq

    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        args.model, dtype=torch.float32, attn_implementation="sdpa", use_kernels=False
    ).eval()
    config = model.config.decoder_config
    n_layers = config.num_hidden_layers
    head_dim = config.head_dim

    os.makedirs(args.output_dir, exist_ok=True)
    work = tempfile.TemporaryDirectory(dir=args.output_dir)
    fp32 = args.fp32_dir or work.name
    os.makedirs(fp32, exist_ok=True)

    print("Exporting encoder...")
    export_graph(
        Encoder(model),
        [torch.randn(1, 1000, model.config.encoder_config.num_mel_bins)],
        os.path.join(fp32, "encoder.onnx"),
        ["input_features"],
        cache_names("cross", n_layers),
        ({1: torch.export.Dim.AUTO},),
    )

    print("Exporting decoder...")
    past = [torch.zeros(1, config.num_key_value_heads, 3, head_dim) for _ in range(2 * n_layers)]
    cross = [torch.zeros(1, config.num_attention_heads, 7, head_dim) for _ in range(2 * n_layers)]
    past_names = cache_names("past", n_layers)
    cross_names = cache_names("cross", n_layers)
    export_graph(
        Decoder(model),
        [torch.tensor([[5, 6]]), *past, *cross],
        os.path.join(fp32, "decoder.onnx"),
        ["input_ids", *past_names, *cross_names],
        ["logits", *cache_names("present", n_layers)],
        # (input_ids, *caches)
        ({1: torch.export.Dim.AUTO}, tuple({2: torch.export.Dim.AUTO} for _ in past + cross)),
    )

    print("Quantizing to int8...")
    # The feed-forward down projections of both graphs need the finer quantization. Without it
    # the encoder changes words, and the 2B decoder drops punctuation and casing in "auto".
    for name, layers in (("encoder", model.config.encoder_config), ("decoder", config)):
        wide_range_shape = [layers.intermediate_size, layers.hidden_size]
        quantize_int8(
            os.path.join(fp32, f"{name}.onnx"),
            os.path.join(args.output_dir, f"{name}.int8.onnx"),
            wide_range_shape,
        )

    if os.path.isdir(args.model):
        tokenizer = os.path.join(args.model, "tokenizer.json")
    else:
        tokenizer = hf_hub_download(args.model, "tokenizer.json")
    shutil.copyfile(tokenizer, os.path.join(args.output_dir, "tokenizer.json"))
    work.cleanup()
    print(f"Done: {args.output_dir}")


if __name__ == "__main__":
    main()
