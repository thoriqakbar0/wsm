"""Offline Theta weight-space latent editing for WSM models.

`Theta` loads a local `WeightSpacePipeline` snapshot offline, encodes a
`WeightModel` into editable latent tensors, and decodes edited latents back
into float32 model weights while preserving tied parameter storage and buffers.
"""

from collections.abc import Mapping, Sequence
import importlib.util
import json
import os
from pathlib import Path

from ._snapshot import _Snapshot
from .editing import WeightModel, _UNSAFE_SUFFIXES, _execution_device, _offline, _require_finite
from .errors import WeightlessError

_REQUIRED_PACKAGES = (
    "torch",
    "transformers",
    "safetensors",
    "diffusers",
    "huggingface_hub",
    "theta",
)
_REQUIRED_FILES = ("preprocessing/lape_config.json", "model/config.json")


def _theta_libraries():
    for package in _REQUIRED_PACKAGES:
        if importlib.util.find_spec(package) is None:
            raise WeightlessError(
                "unsupported_target",
                f"Missing theta dependency '{package}'. Run: pip install 'wsm[theta]'",
            )

    try:
        import torch
        from safetensors import safe_open
        from theta import EncodedModel, WeightSpacePipeline
    except ImportError as error:
        raise WeightlessError(
            "unsupported_target",
            "Theta dependencies are unavailable. Run: pip install 'wsm[theta]'",
        ) from error
    return torch, safe_open, EncodedModel, WeightSpacePipeline


def _validate_snapshot_files(snapshot):
    for relative in snapshot.inventory:
        if Path(relative).suffix in _UNSAFE_SUFFIXES:
            raise WeightlessError(
                "invalid_model",
                f"Local Theta snapshot contained an unsupported file: {relative}",
            )

    for required in _REQUIRED_FILES:
        if required not in snapshot.inventory:
            raise WeightlessError(
                "invalid_model",
                f"Local Theta snapshot is missing required file: {required}",
            )


def _safetensors_shards(path, snapshot):
    single = "model/model.safetensors"
    index_name = "model/model.safetensors.index.json"
    if single in snapshot.inventory:
        if index_name in snapshot.inventory:
            message = "Theta snapshot contains both single and sharded weights"
            raise WeightlessError("invalid_model", message)
        return [path / single]
    if index_name not in snapshot.inventory:
        raise WeightlessError("invalid_model", "Local Theta snapshot has no safetensors weights")

    try:
        index = json.loads((path / index_name).read_text(encoding="utf-8"))
        weight_map = index["weight_map"]
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise WeightlessError("invalid_model", f"Invalid checkpoint index: {index_name}") from error

    if not isinstance(weight_map, dict) or not weight_map:
        raise WeightlessError("invalid_model", f"Invalid checkpoint index: {index_name}")

    shards = set()
    for shard in weight_map.values():
        if not isinstance(shard, str):
            raise WeightlessError("invalid_model", f"Invalid checkpoint index: {index_name}")
        relative = Path("model") / shard
        if (relative.as_posix() not in snapshot.inventory or relative.suffix != ".safetensors"
                or relative.is_absolute() or ".." in relative.parts):
            raise WeightlessError("invalid_model", f"Invalid safetensors shard in {index_name}")
        shards.add(path / relative)
    return sorted(shards)


def _read_weight_keys(path, snapshot, safe_open):
    _validate_snapshot_files(snapshot)
    shards = _safetensors_shards(path, snapshot)
    keys = set()
    for shard in shards:
        try:
            with safe_open(shard, framework="pt") as handle:
                keys.update(handle.keys())
        except Exception as error:
            raise WeightlessError("invalid_model", "Local Theta snapshot could not be loaded") from error
    return keys


def _validate_batch_size(batch_size):
    if type(batch_size) is not int or batch_size <= 0:
        raise WeightlessError("invalid_latents", "batch_size must be a positive integer")


def _prepare_lape(torch, lape):
    if lape is None:
        return None
    if not isinstance(lape, Mapping):
        raise WeightlessError(
            "invalid_conditioning",
            "LAPE conditioning must map parameter names to 1D tensors",
        )

    prepared = {}
    for key, value in lape.items():
        if type(key) is not str:
            raise WeightlessError("invalid_conditioning", "LAPE keys must be parameter name strings")
        if not torch.is_tensor(value):
            raise WeightlessError("invalid_conditioning", f"LAPE value for {key} must be a tensor")
        prepared[key] = value.detach().to(device="cpu").contiguous().clone()
    return prepared


def _prepare_description(torch, description):
    if description is None:
        return None
    if not torch.is_tensor(description):
        raise WeightlessError("invalid_conditioning", "Description conditioning must be a tensor")
    return description.detach().to(device="cpu").contiguous().clone()


def _parameter_layout(torch, model):
    shapes = {}
    canonical_for = {}
    storage_owners = {}
    for name, parameter in model.model.named_parameters(remove_duplicate=False):
        if parameter.dtype != torch.float32:
            raise WeightlessError("unsupported_target", f"{name} must be float32")
        shapes[name] = tuple(parameter.shape)
        storage_key = (parameter.untyped_storage().data_ptr(), int(parameter.storage_offset()))
        owner = storage_owners.setdefault(storage_key, name)
        canonical_for[name] = owner
    return shapes, canonical_for


def _validate_target_model(torch, target, encoded):
    if not isinstance(target, WeightModel):
        raise WeightlessError("unsupported_target", "Target model must be a WeightModel")
    actual_shapes, canonical_names = _parameter_layout(torch, target)
    expected_shapes = encoded._parameter_shapes
    if set(actual_shapes) != set(expected_shapes):
        raise WeightlessError(
            "invalid_model",
            "Target model parameters do not match the encoded Theta latents",
        )

    for name, expected_shape in expected_shapes.items():
        if actual_shapes[name] != expected_shape:
            message = (
                f"Target model parameter {name} shape {actual_shapes[name]} "
                f"does not match encoded shape {expected_shape}"
            )
            raise WeightlessError("invalid_model", message)
    if canonical_names != encoded._canonical_names:
        raise WeightlessError("invalid_model", "Target tied weights do not match the encoded model")


def _validate_latents(torch, encoded):
    if not isinstance(encoded, ThetaLatents):
        raise WeightlessError("invalid_latents", "Encoded latents must come from Theta.encode()")
    latents = encoded.latents
    if not isinstance(latents, Sequence) or isinstance(latents, (str, bytes)):
        raise WeightlessError("invalid_latents", "Encoded latents must be a sequence of tensors")
    if len(latents) != len(encoded._latent_shapes):
        message = f"Expected {len(encoded._latent_shapes)} latent window(s), got {len(latents)}"
        raise WeightlessError("invalid_latents", message)

    validated = []
    for index, (tensor, expected_shape) in enumerate(zip(latents, encoded._latent_shapes, strict=True)):
        if not torch.is_tensor(tensor) or not tensor.dtype.is_floating_point:
            message = f"Latent window {index} must be a floating-point tensor"
            raise WeightlessError("invalid_latents", message)
        if tuple(tensor.shape) != expected_shape:
            message = (
                f"Latent window {index} shape {tuple(tensor.shape)} "
                f"does not match expected {expected_shape}"
            )
            raise WeightlessError("invalid_latents", message)
        detached = tensor.detach().to(device="cpu").contiguous()
        if not bool(torch.isfinite(detached).all().item()):
            raise WeightlessError("nonfinite", f"Nonfinite values in latent window {index}")
        validated.append(detached)
    return validated


def _extract_decoded_parameters(torch, raw_state_dict, encoded):
    canonical_decoded = {}
    for name in encoded._parameter_shapes:
        canonical = encoded._canonical_names[name]
        if canonical in canonical_decoded:
            continue
        if canonical not in raw_state_dict:
            message = f"Decoded state dict is missing parameter {canonical}"
            raise WeightlessError("invalid_model", message)

        tensor = raw_state_dict[canonical].detach().to(device="cpu", dtype=torch.float32).contiguous()
        expected_shape = encoded._parameter_shapes[canonical]
        if tuple(tensor.shape) != expected_shape:
            message = (
                f"Decoded parameter {canonical} shape {tuple(tensor.shape)} "
                f"does not match expected {expected_shape}"
            )
            raise WeightlessError("invalid_model", message)
        if not bool(torch.isfinite(tensor).all().item()):
            raise WeightlessError("nonfinite", f"Nonfinite decoded values in {canonical}")
        canonical_decoded[canonical] = tensor

    return {
        name: canonical_decoded[encoded._canonical_names[name]].clone()
        for name in encoded._parameter_shapes
    }


def _apply_decoded_parameters(torch, target, decoded):
    with torch.no_grad():
        for name, parameter in target.model.named_parameters(remove_duplicate=True):
            updated = decoded[name].to(device=target.device, dtype=torch.float32)
            parameter.copy_(updated)


class ThetaLatents:
    """Editable Theta latent windows paired with their encoded model layout."""

    def __init__(
        self,
        latents,
        *,
        state_dict,
        parameter_shapes,
        canonical_names,
        latent_shapes,
        lape=None,
    ):
        self.latents = latents
        self._state_dict = state_dict
        self._parameter_shapes = parameter_shapes
        self._canonical_names = canonical_names
        self._latent_shapes = latent_shapes
        self._lape = lape

    @property
    def parameter_names(self):
        """Ordered parameter names captured from the encoded WeightModel."""
        return tuple(self._parameter_shapes)

    def clone(self):
        """Return an independent copy with cloned latent tensors for branching edits."""
        cloned_latents = [tensor.detach().clone() for tensor in self.latents]
        cloned_lape = (
            {name: tensor.clone() for name, tensor in self._lape.items()}
            if self._lape is not None
            else None
        )
        return ThetaLatents(
            cloned_latents,
            state_dict=self._state_dict,
            parameter_shapes=dict(self._parameter_shapes),
            canonical_names=dict(self._canonical_names),
            latent_shapes=tuple(self._latent_shapes),
            lape=cloned_lape,
        )


class Theta:
    """Offline handle for encoding and decoding WeightModel parameters with Theta."""

    def __init__(self, pipeline, *, source_snapshot_sha256=None):
        self.pipeline = pipeline
        self.model = pipeline.model
        self._source_snapshot_sha256 = source_snapshot_sha256
        self.model.eval()
        self.model.requires_grad_(False)
        try:
            self.device = next(self.model.parameters()).device
        except StopIteration as error:
            raise WeightlessError("invalid_model", "Theta model has no parameters") from error

    @property
    def source_snapshot_sha256(self):
        """Content identity captured when the local Theta snapshot was loaded."""
        return self._source_snapshot_sha256

    @classmethod
    def load(cls, local_path, device="cpu", *, verify_full=False):
        """Load a local Theta WeightSpacePipeline snapshot offline."""
        torch, safe_open, _, pipeline_cls = _theta_libraries()
        requested = _execution_device(torch, device)
        if type(local_path) is not str and not isinstance(local_path, os.PathLike):
            raise WeightlessError("invalid_model", "Local Theta snapshot could not be loaded")
        path = Path(local_path).absolute()
        if not path.is_dir():
            raise WeightlessError("invalid_model", "Local Theta snapshot could not be loaded")

        snapshot = _Snapshot.load(path, verify_full=verify_full)
        saved_keys = _read_weight_keys(path, snapshot, safe_open)

        try:
            with _offline():
                pipeline = pipeline_cls.from_pretrained(path, local_files_only=True, use_safetensors=True)
            missing = sorted(set(pipeline.model.state_dict().keys()) - saved_keys)
            if missing:
                joined = ", ".join(missing)
                raise WeightlessError(
                    "invalid_model",
                    f"Local Theta snapshot is missing required weights: {joined}",
                )
            pipeline.to(requested)
            snapshot.check_metadata()
        except WeightlessError:
            raise
        except (OSError, ValueError, TypeError, KeyError, RuntimeError) as error:
            raise WeightlessError("invalid_model", "Local Theta snapshot could not be loaded") from error

        loaded = cls(pipeline, source_snapshot_sha256=snapshot.sha256)
        actual = loaded.device
        if actual.type != requested.type or (
            requested.index is not None and actual.index != requested.index
        ):
            raise WeightlessError("unsupported_target", "Theta parameters are not on the requested device")
        return loaded

    def encode(self, model, *, lape=None, batch_size=32):
        """Encode a WeightModel into editable Theta latent tensors."""
        torch, _, _, _ = _theta_libraries()
        if not isinstance(model, WeightModel):
            raise WeightlessError("unsupported_target", "Theta.encode() requires a WeightModel")
        _validate_batch_size(batch_size)
        _require_finite(model.model)
        parameter_shapes, canonical_names = _parameter_layout(torch, model)
        prepared_lape = _prepare_lape(torch, lape)

        try:
            with _offline():
                raw = self.pipeline.encode(model.model, lape=prepared_lape, batch_size=batch_size)
        except WeightlessError:
            raise
        except (TypeError, ValueError) as error:
            raise WeightlessError("invalid_conditioning", str(error)) from error

        # Clone outside inference_mode so callers can edit latents in place.
        latents = [tensor.detach().to(device="cpu").contiguous().clone() for tensor in raw.latents]
        if not latents:
            raise WeightlessError("invalid_latents", "Theta encoder produced no latent windows")
        for index, tensor in enumerate(latents):
            if not bool(torch.isfinite(tensor).all().item()):
                raise WeightlessError("nonfinite", f"Nonfinite values in encoded latent window {index}")

        reference_state = {
            key: tensor.detach().to(device="cpu").contiguous().clone()
            for key, tensor in raw.state_dict.items()
        }
        return ThetaLatents(
            latents,
            state_dict=reference_state,
            parameter_shapes=parameter_shapes,
            canonical_names=canonical_names,
            latent_shapes=tuple(tuple(tensor.shape) for tensor in latents),
            lape=prepared_lape,
        )

    def decode(self, encoded, target=None, *, lape=None, description=None, batch_size=32):
        """Decode Theta latents into float32 parameter tensors, optionally applying to target."""
        torch, _, encoded_model_cls, _ = _theta_libraries()
        _validate_batch_size(batch_size)
        validated_latents = _validate_latents(torch, encoded)
        if target is not None:
            _validate_target_model(torch, target, encoded)

        resolved_lape = encoded._lape if lape is None else _prepare_lape(torch, lape)
        prepared_description = _prepare_description(torch, description)
        payload = encoded_model_cls(latents=validated_latents, state_dict=encoded._state_dict)

        try:
            with _offline():
                raw = self.pipeline.decode(
                    payload,
                    lape=resolved_lape,
                    description=prepared_description,
                    batch_size=batch_size,
                )
        except WeightlessError:
            raise
        except (TypeError, ValueError) as error:
            raise WeightlessError("invalid_conditioning", str(error)) from error

        decoded = _extract_decoded_parameters(torch, raw.state_dict, encoded)
        if target is not None:
            _apply_decoded_parameters(torch, target, decoded)
        return decoded
