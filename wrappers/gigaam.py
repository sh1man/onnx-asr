"""Wrapper for GigaAM models."""

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Literal

import gigaam
import numpy as np
import numpy.typing as npt
import torch

from onnx_asr.asr import TimestampedResult


class GigaamASR:
    """Wrapper model for GigaAM ASR."""

    def __init__(self, model: str, device: str = "cpu", head: str | None = None):
        """Load a model by its GigaAM name, e.g. v3_e2e_ctc or v4_ctc."""
        self.device = device
        self.model: Any = gigaam.load_model(model, device=device, fp16_encoder=False)
        if hasattr(self.model, "heads"):
            self.heads = self.model.heads
            self.decodings = self.model.decodings
        else:
            self.heads = {"default": self.model.head}
            self.decodings = {"default": self.model.decoding}
        self.head = head or next(iter(self.heads))
        if self.head not in self.heads:
            msg = f"Unknown head {self.head!r}; available heads: {list(self.heads)}"
            raise ValueError(msg)

    @staticmethod
    def _get_sample_rate() -> Literal[8_000, 16_000]:
        return 16_000

    @torch.inference_mode()
    def recognize_batch(
        self, waveforms: npt.NDArray[np.float32], waveforms_len: npt.NDArray[np.int64], /, **kwargs: object | None
    ) -> Iterator[TimestampedResult]:
        """Recognize waveforms batch."""
        head = kwargs.get("head", self.head)
        if not isinstance(head, str) or head not in self.heads:
            msg = f"Unknown head {head!r}; available heads: {list(self.heads)}"
            raise ValueError(msg)
        encoded, lengths = self.model.forward(
            torch.from_numpy(waveforms).to(self.device),
            torch.from_numpy(waveforms_len).to(self.device),
            language=kwargs.get("language"),
        )
        results = self.decodings[head].decode(self.heads[head], encoded, lengths)
        return (TimestampedResult(result if isinstance(result, str) else result[0]) for result in results)

    @torch.no_grad()
    def export(self, path: str | Path) -> None:
        """Export models and vocabularies; v4 and Multilingual-v2 use Dynamo with opset 20."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        model = self.model
        cfg = model.cfg
        v4_ctc = cfg.model_name == "v4_ctc"
        dual_rnnt = cfg.model_name in ("v4_rnnt", "multilingual_v2_rnnt")
        if v4_ctc or dual_rnnt:
            self.model.cpu().float().eval()
            self.device = "cpu"
        if v4_ctc:
            _GigaamDualCtc(model).export(path / f"{cfg.model_name}.onnx")
        elif dual_rnnt:
            _GigaamRnntEncoder(model).export(path / f"{cfg.model_name}_encoder.onnx")
            # Preserve the state I/O expected by the existing RNNT adapter.
            names = {"hi": "h.1", "ci": "c.1", "ho": "h", "co": "c"}
            for head_name, head in model.heads.items():
                prefix = cfg.model_name if head_name == "raw" else f"{cfg.model_name}_{head_name}"
                for part in ("decoder", "joint"):
                    module = getattr(head, part)
                    batch = torch.export.Dim("batch", min=1)
                    shapes = ({0: batch}, {1: batch}, {1: batch}) if part == "decoder" else ({0: batch}, {0: batch})
                    torch.onnx.export(
                        module,
                        module.input_example(2),
                        path / f"{prefix}_{part}.onnx",
                        input_names=[names.get(name, name) for name in module.input_names()],
                        output_names=[names.get(name, name) for name in module.output_names()],
                        dynamic_shapes=shapes,
                        opset_version=20,
                        dynamo=True,
                        external_data=False,
                    )
        else:
            self.model.to_onnx(str(path))

        config = {
            "model_type": f"gigaam-{cfg.model_name.replace('_', '-')}",
            "version": cfg.model_name.split("_", 1)[0],
            "features_size": cfg.preprocessor.features,
            "subsampling_factor": model.encoder.subsampling_factor,
        }
        decoding = next(iter(self.decodings.values()))
        if hasattr(decoding, "max_symbols"):
            config["max_tokens_per_step"] = decoding.max_symbols
        language_embedding = getattr(model, "language_embedding", None)
        if language_embedding is not None:
            config.update(
                version="v4",
                language_slots=language_embedding.slots | {"kz": language_embedding.slots["kk"]},
                default_language=model.default_language or language_embedding.default,
            )
        with (path / "config.json").open("w") as f:
            json.dump(config, f, indent=4)

        for name, decoding in self.decodings.items():
            suffix = "" if name in ("default", "raw") else f"_{name}"
            with (path / f"{cfg.model_name}{suffix}_vocab.txt").open("w") as f:
                tokenizer = decoding.tokenizer
                for i in range(len(tokenizer)):
                    token = tokenizer.id_to_str(i).replace(" ", "\u2581")
                    f.write(f"{token} {i}\n")
                f.write(f"<blk> {decoding.blank_id}\n")


class _GigaamRnntEncoder(torch.nn.Module):
    def __init__(self, model: Any):
        super().__init__()
        self.encoder = model.encoder
        self.language_embedding = getattr(model, "language_embedding", None)
        self.language_fusion = getattr(model, "language_fusion", None)

    def forward(
        self, audio_signal: torch.Tensor, length: torch.Tensor, language_vector: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.language_embedding is None:
            encoded, lengths = self.encoder(audio_signal, length)
        else:
            embedding = self.language_embedding.forward_for_export(language_vector)
            encoded, lengths = self.encoder(audio_signal, length, lang_embedding=embedding)
            if self.language_fusion is not None:
                encoded = self.language_fusion(encoded, embedding)
        return encoded, lengths.to(torch.int32)

    @torch.no_grad()
    def export(self, filename: str | Path) -> None:
        batch = torch.export.Dim("batch", min=1)
        inputs = (torch.randn(2, self.encoder.feat_in, 96), torch.tensor([96, 80], dtype=torch.int64))
        names = ["audio_signal", "length"]
        shapes = {"audio_signal": {0: batch, 2: torch.export.Dim.AUTO}, "length": {0: batch}}
        if self.language_embedding is not None:
            inputs = (*inputs, torch.eye(self.language_embedding.weight.shape[0])[:2])
            names.append("language_vector")
            shapes["language_vector"] = {0: batch}
        torch.onnx.export(
            self.eval(),
            inputs,
            filename,
            input_names=names,
            output_names=["encoded", "encoded_len"],
            dynamic_shapes=shapes,
            opset_version=20,
            dynamo=True,
            external_data=False,
        )
        _strip_sdpa_isnan_where(Path(filename))


def _is_zero_scalar(graph: Any, name: str, producers: dict[str, Any]) -> bool:
    from onnx import numpy_helper  # noqa: PLC0415

    for init in graph.initializer:
        if init.name == name:
            arr = numpy_helper.to_array(init)
            return bool(arr.size == 1 and float(arr.reshape(-1)[0]) == 0.0)
    node = producers.get(name)
    if node is not None and node.op_type == "Constant":
        for attr in node.attribute:
            if attr.name == "value":
                arr = numpy_helper.to_array(attr.t)
                return bool(arr.size == 1 and float(arr.reshape(-1)[0]) == 0.0)
            if attr.name == "value_float":
                return bool(attr.f == 0.0)
    return False


def _comes_from_softmax(name: str, producers: dict[str, Any]) -> bool:
    src = producers.get(name)
    if src is None:
        return False
    if src.op_type == "Softmax":
        return True
    prev = producers.get(src.input[0]) if src.input else None
    return prev is not None and prev.op_type == "Softmax"


def _match_sdpa_isnan_where(graph: Any, node: Any, producers: dict[str, Any]) -> tuple[Any, str] | None:
    if node.op_type != "Where" or len(node.input) != 3:
        return None
    cond_name, true_name, false_name = node.input
    cond_node = producers.get(cond_name)
    if cond_node is None or cond_node.op_type != "IsNaN" or cond_node.input[0] != false_name:
        return None
    if not _is_zero_scalar(graph, true_name, producers) or not _comes_from_softmax(false_name, producers):
        return None
    return cond_node, false_name


def _strip_sdpa_isnan_where(path: Path) -> int:
    """Remove redundant Where(IsNaN(x), 0, x) after Softmax that breaks TensorRT attention fusion."""
    import onnx  # noqa: PLC0415

    model = onnx.load(str(path), load_external_data=False)
    graph = model.graph
    producers = {out: node for node in graph.node for out in node.output}
    node_idx = {id(node): i for i, node in enumerate(graph.node)}

    replacements: dict[str, str] = {}
    remove_idx: set[int] = set()
    for i, node in enumerate(graph.node):
        matched = _match_sdpa_isnan_where(graph, node, producers)
        if matched is None:
            continue
        cond_node, false_name = matched
        replacements[node.output[0]] = false_name
        remove_idx.update((i, node_idx[id(cond_node)]))

    if not replacements:
        return 0

    for node in graph.node:
        for k, inp in enumerate(node.input):
            if inp in replacements:
                node.input[k] = replacements[inp]
    for out in graph.output:
        if out.name in replacements:
            out.name = replacements[out.name]

    kept = [node for i, node in enumerate(graph.node) if i not in remove_idx]
    del graph.node[:]
    graph.node.extend(kept)
    onnx.save_model(model, str(path))
    return len(replacements)


class _GigaamDualCtc(torch.nn.Module):
    def __init__(self, model: Any):
        super().__init__()
        self.encoder = model.encoder
        self.names = list(model.heads)
        self.heads = torch.nn.ModuleList(model.heads.values())

    def forward(self, features: torch.Tensor, feature_lengths: torch.Tensor) -> tuple[torch.Tensor, ...]:
        encoded, lengths = self.encoder(features, feature_lengths)
        return *(head(encoded) for head in self.heads), lengths

    @torch.no_grad()
    def export(self, filename: str | Path) -> None:
        features = torch.randn(2, self.encoder.feat_in, 96)
        lengths = torch.tensor([96, 80], dtype=torch.int64)
        outputs = [f"{name}_log_probs" for name in self.names]
        batch = torch.export.Dim("batch", min=1)
        torch.onnx.export(
            self.eval(),
            (features, lengths),
            filename,
            input_names=["features", "feature_lengths"],
            output_names=[*outputs, "encoded_lengths"],
            dynamic_shapes={
                "features": {0: batch, 2: torch.export.Dim.AUTO},
                "feature_lengths": {0: batch},
            },
            opset_version=20,
            dynamo=True,
            external_data=False,
        )
        _strip_sdpa_isnan_where(Path(filename))
