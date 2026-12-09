"""Single-file Kaggle entrypoint for two verifier-backed Qwen3-4B evaluations.

Full mode runs the synthetic authorized-portal pilot and the Kashmir toy scam
integration evaluation with the same initialized model backend.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import json
import logging
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
import traceback
import uuid
import zipfile

REPOSITORY_URL = "https://github.com/shaheennabi/open-posttraining-system.git"
DEFAULT_REPO_REF = "main"
MODEL_NAME = "Qwen/Qwen3-4B-Instruct-2507"
MODEL_REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
EXPECTED_BYTES = 8_045_591_552
MIN_DISK_BYTES = EXPECTED_BYTES * 2
EXPERIMENT_SPEC = "evaluation/examples/stage16_portal_pair.json"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("preflight", "smoke", "evaluation", "full"), default="full")
    parser.add_argument("--repo-url", default=REPOSITORY_URL)
    parser.add_argument("--repo-ref", default=DEFAULT_REPO_REF)
    parser.add_argument("--repetitions", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--device-backend", choices=("auto", "tpu", "gpu"), default="tpu")
    parser.add_argument("--model-config", type=Path)
    return parser.parse_args(argv)


def discover_repository(start=None):
    current = Path(start or __file__).resolve()
    if current.is_file():
        current = current.parent
    for candidate in (current, *current.parents):
        if (candidate / "pyproject.toml").is_file() and (candidate / "models/qwen3_4b.py").is_file():
            return candidate
    return None


def bootstrap_repository(args, work_root):
    root = discover_repository()
    if root is None:
        root = work_root / "open-posttraining-system-source"
        if not (root / "pyproject.toml").is_file():
            root.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(["git", "clone", "--filter=blob:none", args.repo_url, str(root)], check=True)
        else:
            origin = subprocess.run(["git", "-C", str(root), "remote", "get-url", "origin"],
                                    check=False, capture_output=True, text=True).stdout.strip()
            if origin and origin != args.repo_url:
                subprocess.run(["git", "-C", str(root), "remote", "set-url", "origin", args.repo_url], check=True)
        subprocess.run(["git", "-C", str(root), "fetch", "--depth", "1", "origin", args.repo_ref], check=True)
        subprocess.run(["git", "-C", str(root), "checkout", "--detach", "FETCH_HEAD"], check=True)
    root = root.resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    try:
        sha = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], check=True,
                             capture_output=True, text=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        sha = "unavailable (source is not a Git checkout)"
    if len(args.repo_ref) == 40 and sha != args.repo_ref:
        raise RuntimeError(f"checked-out source SHA {sha} does not match requested immutable ref {args.repo_ref}")
    if root == discover_repository() and len(args.repo_ref) != 40:
        resolved_ref = subprocess.run(["git", "-C", str(root), "rev-parse", f"{args.repo_ref}^{{commit}}"],
                                      check=False, capture_output=True, text=True).stdout.strip()
        if not resolved_ref or resolved_ref != sha:
            raise RuntimeError(f"the local checkout is {sha}, not requested --repo-ref {args.repo_ref}; "
                               "run the standalone file outside the checkout to bootstrap that ref")
    return root, sha


def _version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def package_versions():
    names = ("jax", "jaxlib", "flax", "numpy", "safetensors", "tokenizers", "huggingface-hub",
             "transformers", "datasets", "requests", "pytest")
    return {name: _version(name) for name in names}


def ensure_non_jax_dependencies(root):
    before = package_versions()
    if not before["jax"] or not before["jaxlib"]:
        raise RuntimeError("JAX and JAXLIB must already be installed as a compatible Kaggle TPU pair; refusing to replace them")
    required = {"safetensors": "safetensors==0.7.0", "tokenizers": "tokenizers==0.22.2",
                "huggingface_hub": "huggingface_hub==0.36.2", "requests": "requests"}
    missing = [spec for module, spec in required.items() if importlib.util.find_spec(module) is None]
    if missing:
        subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", *missing], check=True)
    after = package_versions()
    if before["jax"] != after["jax"] or before["jaxlib"] != after["jaxlib"]:
        raise RuntimeError("dependency setup changed JAX/JAXLIB; refusing to continue")
    return {"before": before, "after": after, "installed_missing": missing, "jax_replaced": False}


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")


def _available_ram():
    try:
        import psutil
        return int(psutil.virtual_memory().available)
    except ImportError:
        try:
            return int(os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"))
        except (AttributeError, OSError, ValueError):
            return None


def validate_tpu(report_dir, minimum_disk_bytes=MIN_DISK_BYTES, *, root=None, config_path=None):
    import jax
    import jax.numpy as jnp
    from jax.sharding import NamedSharding, PartitionSpec as P
    from distributed.tpu_mesh import create_inference_mesh, select_replica_mesh
    checkpoint_status = None
    disk_path = report_dir
    required_disk_bytes = minimum_disk_bytes
    if root is not None and config_path is not None:
        checkpoint_status = checkpoint_assets_status(root, config_path)
        if checkpoint_status["checkpoint_directory"] is not None:
            disk_path = checkpoint_status["checkpoint_directory"]
            while not disk_path.exists() and disk_path != disk_path.parent:
                disk_path = disk_path.parent
        if checkpoint_status["complete"]:
            required_disk_bytes = 0
    usage = shutil.disk_usage(disk_path)
    devices = jax.devices("tpu")
    local = jax.local_devices(backend="tpu")
    report = {"python": sys.version, "os": platform.platform(), "ram_available_bytes": _available_ram(),
              "disk": {"checked_path": str(disk_path), "total_bytes": usage.total, "free_bytes": usage.free,
                       "required_free_bytes": required_disk_bytes,
                       "checkpoint_state": ("complete" if checkpoint_status and checkpoint_status["complete"]
                                            else "missing_or_incomplete" if checkpoint_status else "not_inspected"),
                       "checkpoint_reason": checkpoint_status["reason"] if checkpoint_status else None},
              "kaggle": {k: os.environ.get(k) for k in ("KAGGLE_KERNEL_RUN_TYPE", "KAGGLE_URL_BASE")},
              "packages": package_versions(), "process_count": jax.process_count(),
              "process_index": jax.process_index(), "device_count": len(devices),
              "addressable_device_count": len(local),
              "devices": [{"id": d.id, "platform": d.platform, "device_kind": d.device_kind,
                           "process_index": d.process_index, "coords": str(getattr(d, "coords", None))} for d in devices]}
    _write(report_dir / "preflight/runtime_report.json", report)
    if usage.free < required_disk_bytes:
        raise RuntimeError(f"insufficient disk: {usage.free} free bytes; need at least {required_disk_bytes} "
                           "before downloading the incomplete checkpoint")
    if len(devices) < 8 or len(local) < 8:
        raise RuntimeError(f"need eight addressable TPU devices; observed {len(devices)} total and {len(local)} local")
    mesh, topology = create_inference_mesh(platform="tpu", require_local_process=True)
    if dict(mesh.shape) != {"replica": 2, "model": 4}:
        raise RuntimeError(f"unexpected mesh shape {mesh.shape}")
    replicas = [select_replica_mesh(mesh, r) for r in (0, 1)]
    if any(dict(m.shape) != {"replica": 1, "model": 4} for m in replicas):
        raise RuntimeError("a selected replica mesh does not have expected (1,4) shape")
    x = jax.device_put(jnp.arange(8, dtype=jnp.float32).reshape(2, 4),
                       NamedSharding(mesh, P("replica", "model")))
    sums = jax.jit(lambda a: jnp.sum(a, axis=1))(x)
    sums.block_until_ready()
    result = {"mesh_shape": dict(mesh.shape), "logical_device_order": list(topology.logical_device_order),
              "replica_mesh_shapes": [dict(m.shape) for m in replicas],
              "collective_row_sums": jax.device_get(sums).tolist(), "tpu_computation_passed": True}
    _write(report_dir / "preflight/mesh_validation.json", result)
    return {**report, **result}


def _nvidia_smi_report():
    executable = shutil.which("nvidia-smi")
    if not executable:
        return {"availability": "unavailable", "reason": "nvidia-smi executable not found"}
    result = subprocess.run([executable, "--query-gpu=index,name,compute_cap,memory.total,memory.free,driver_version",
                             "--format=csv,noheader,nounits"], capture_output=True, text=True,
                            check=False, timeout=15)
    return {"availability": "available" if result.returncode == 0 else "query_failed",
            "return_code": result.returncode, "gpu_rows": result.stdout.strip().splitlines(),
            "stderr": result.stderr.strip() or None}


def validate_model_axis_collective(mesh):
    """Verify distinct model-shard inputs are summed and replicated to both devices."""
    import jax
    import jax.numpy as jnp
    from jax.sharding import NamedSharding, PartitionSpec as P

    if dict(mesh.shape) != {"replica": 1, "model": 2}:
        raise RuntimeError(f"model-axis collective requires mesh (1,2), got {dict(mesh.shape)}")
    expected_spec = P("replica", "model")
    values = jax.device_put(jnp.asarray([[0.0, 1.0]], dtype=jnp.float32), NamedSharding(mesh, expected_spec))
    if values.shape != (1, 2) or tuple(values.sharding.spec) != tuple(expected_spec):
        raise RuntimeError(f"collective input has shape {values.shape} and sharding {values.sharding.spec}; "
                           "expected shape (1,2) with P('replica','model')")
    input_shards = list(values.addressable_shards)
    input_by_device = {f"{shard.device.platform}:{shard.device.id}": jax.device_get(shard.data).tolist()
                       for shard in input_shards}
    input_local_shapes = {f"{shard.device.platform}:{shard.device.id}": list(shard.data.shape)
                          for shard in input_shards}
    if len(input_shards) != 2 or len(input_by_device) != 2:
        raise RuntimeError(f"collective input did not shard across two distinct devices: {input_by_device}")
    if any(shape != [1, 1] for shape in input_local_shapes.values()):
        raise RuntimeError(f"expected a (1,1) input tile on each model device, got {input_local_shapes}")
    input_values = [part[0][0] for part in input_by_device.values() if len(part) == 1 and len(part[0]) == 1]
    if sorted(input_values) != [0.0, 1.0]:
        raise RuntimeError(f"model-axis devices did not receive distinct collective inputs: {input_by_device}")

    # Each device receives a local (1,1) tile. psum preserves those dimensions;
    # remove only the known singleton model-tile dimension so P('replica') maps
    # to a rank-1 global output. The replica singleton remains intentional.
    collective = jax.shard_map(lambda shard: jax.lax.psum(shard, "model")[:, 0], mesh=mesh,
                               in_specs=expected_spec, out_specs=P("replica"), check_vma=False)
    sums = jax.jit(collective)(values)
    sums.block_until_ready()
    observed_array = jax.device_get(sums)
    observed = observed_array.tolist()
    output_shards = list(sums.addressable_shards)
    output_by_device = {f"{shard.device.platform}:{shard.device.id}": jax.device_get(shard.data).tolist()
                        for shard in output_shards}
    output_local_shapes = {f"{shard.device.platform}:{shard.device.id}": list(shard.data.shape)
                           for shard in output_shards}
    if observed_array.shape != (1,) or observed != [1.0]:
        raise RuntimeError(f"two-GPU model-axis collective returned shape {observed_array.shape} value {observed}; "
                           "expected shape (1,) value [1.0]")
    if (len(output_shards) != 2 or set(output_by_device) != set(input_by_device)
            or any(shape != [1] for shape in output_local_shapes.values())
            or any(part != [1.0] for part in output_by_device.values())):
        raise RuntimeError(f"collective result was not replicated with value 1.0 on both model devices: "
                           f"{output_by_device}")
    return {"collective_input_shape": list(values.shape), "collective_input_sharding": str(values.sharding.spec),
            "collective_input_local_shapes": input_local_shapes, "collective_input_by_device": input_by_device,
            "collective_output_shape": list(observed_array.shape),
            "collective_output_sharding": str(sums.sharding.spec),
            "collective_output_local_shapes": output_local_shapes, "collective_output_by_device": output_by_device,
            "collective_model_sum": observed}


def validate_gpu(report_dir, minimum_disk_bytes=MIN_DISK_BYTES, *, root=None, config_path=None):
    """Validate exactly two local JAX GPUs, a 1x2 mesh, and a model-axis collective."""
    import jax
    from distributed.gpu_mesh import create_gpu_inference_mesh

    checkpoint_status = checkpoint_assets_status(root, config_path) if root is not None and config_path is not None else None
    disk_path = report_dir
    required_disk_bytes = minimum_disk_bytes
    if checkpoint_status and checkpoint_status["checkpoint_directory"] is not None:
        disk_path = checkpoint_status["checkpoint_directory"]
        while not disk_path.exists() and disk_path != disk_path.parent:
            disk_path = disk_path.parent
    if checkpoint_status and checkpoint_status["complete"]:
        required_disk_bytes = 0
    usage = shutil.disk_usage(disk_path)
    try:
        devices = list(jax.devices("gpu"))
        local_devices = list(jax.local_devices(backend="gpu"))
        mesh, topology = create_gpu_inference_mesh()
    except Exception as exc:
        try:
            visible = [{"id": int(device.id), "platform": str(device.platform),
                        "device_kind": getattr(device, "device_kind", None),
                        "process_index": int(device.process_index)} for device in jax.devices()]
        except Exception:
            visible = []
        report = {"python": sys.version, "os": platform.platform(), "packages": package_versions(),
                  "requested_backend": "gpu", "visible_devices": visible,
                  "nvidia_smi": _nvidia_smi_report(),
                  "disk": {"checked_path": str(disk_path), "total_bytes": usage.total, "free_bytes": usage.free,
                           "required_free_bytes": required_disk_bytes,
                           "checkpoint_state": "complete" if checkpoint_status and checkpoint_status["complete"]
                           else "missing_or_incomplete" if checkpoint_status else "not_inspected",
                           "checkpoint_reason": checkpoint_status["reason"] if checkpoint_status else None},
                  "device_discovery_error": f"{type(exc).__name__}: {exc}"}
        _write(report_dir / "preflight/runtime_report.json", report)
        raise RuntimeError(f"GPU preflight failed: {type(exc).__name__}: {exc}") from exc
    report = {"python": sys.version, "os": platform.platform(), "ram_available_bytes": _available_ram(),
              "packages": package_versions(), "requested_backend": "gpu", "process_count": jax.process_count(),
              "process_index": jax.process_index(), "device_count": len(devices),
              "jax_disable_jit": bool(jax.config.jax_disable_jit),
              "addressable_device_count": len(local_devices), "devices": topology.to_dict()["devices"],
              "devices_by_process": topology.to_dict()["devices_by_process"],
              "physical_connectivity": "unknown", "nvidia_smi": _nvidia_smi_report(),
              "disk": {"checked_path": str(disk_path), "total_bytes": usage.total, "free_bytes": usage.free,
                       "required_free_bytes": required_disk_bytes,
                       "checkpoint_state": "complete" if checkpoint_status and checkpoint_status["complete"]
                       else "missing_or_incomplete" if checkpoint_status else "not_inspected",
                       "checkpoint_reason": checkpoint_status["reason"] if checkpoint_status else None}}
    _write(report_dir / "preflight/runtime_report.json", report)
    if usage.free < required_disk_bytes:
        raise RuntimeError(f"insufficient disk: {usage.free} free bytes; need at least {required_disk_bytes} "
                           "before downloading the incomplete checkpoint")
    if dict(mesh.shape) != {"replica": 1, "model": 2}:
        raise RuntimeError(f"unexpected GPU mesh shape {dict(mesh.shape)}; expected replica=1, model=2")
    try:
        collective_report = validate_model_axis_collective(mesh)
    except Exception as exc:
        report["collective_validation_passed"] = False
        report["collective_validation_error"] = {"type": type(exc).__name__, "message": str(exc)}
        _write(report_dir / "preflight/runtime_report.json", report)
        raise
    result = {"mesh_shape": dict(mesh.shape), "logical_device_order": list(topology.logical_device_order),
              **collective_report, "gpu_computation_passed": True}
    report["collective_validation_passed"] = True
    report.update(collective_report)
    _write(report_dir / "preflight/runtime_report.json", report)
    _write(report_dir / "preflight/mesh_validation.json", result)
    return {**report, **result}


def _config_paths(root, config_path):
    path = config_path if config_path.is_absolute() else root / config_path
    raw = json.loads(path.read_text(encoding="utf-8"))
    paths = {key: (Path(raw[key]) if Path(raw[key]).is_absolute() else root / raw[key]).resolve()
             for key in ("checkpoint_path", "tokenizer_path", "tokenizer_config_path",
                         "architecture_config_path", "checkpoint_index_path")}
    return raw, paths


def checkpoint_assets_status(root, config_path):
    """Check the local checkpoint's required assets and Safetensors headers cheaply."""
    checkpoint_dir = None
    try:
        raw, paths = _config_paths(root, config_path)
        checkpoint_dir = paths["checkpoint_path"]
        if raw.get("model_name") != "Qwen3-4B-Instruct-2507" or raw.get("checkpoint_revision") != MODEL_REVISION:
            raise ValueError("model configuration does not match the pinned Qwen3-4B checkpoint")
        required = {"architecture_config": paths["architecture_config_path"],
                    "checkpoint_index": paths["checkpoint_index_path"],
                    "tokenizer": paths["tokenizer_path"],
                    "tokenizer_config": paths["tokenizer_config_path"]}
        missing = [label for label, path in required.items() if not path.is_file() or path.stat().st_size <= 0]
        if missing:
            raise FileNotFoundError(f"required checkpoint assets are missing or empty: {missing}")
        architecture = json.loads(paths["architecture_config_path"].read_text(encoding="utf-8"))
        tokenizer_config = json.loads(paths["tokenizer_config_path"].read_text(encoding="utf-8"))
        json.loads(paths["tokenizer_path"].read_text(encoding="utf-8"))
        if not isinstance(architecture, dict) or not isinstance(tokenizer_config, dict):
            raise ValueError("architecture or tokenizer config is not a JSON object")
        index = json.loads(paths["checkpoint_index_path"].read_text(encoding="utf-8"))
        weight_map = index.get("weight_map") if isinstance(index, dict) else None
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError("checkpoint index has no valid weight_map")
        shard_names = sorted(set(weight_map.values()))
        if not shard_names or any(not isinstance(name, str) or not name for name in shard_names):
            raise ValueError("checkpoint index contains invalid shard names")
        expected_by_shard = {name: {tensor for tensor, shard in weight_map.items() if shard == name}
                              for name in shard_names}
        dtype_counts = {}
        for shard_name in shard_names:
            shard_path = (checkpoint_dir / shard_name).resolve()
            try:
                shard_path.relative_to(checkpoint_dir)
            except ValueError as exc:
                raise ValueError(f"checkpoint index shard path escapes checkpoint directory: {shard_name}") from exc
            if not shard_path.is_file() or shard_path.stat().st_size <= 8:
                raise FileNotFoundError(f"checkpoint shard is missing or empty: {shard_name}")
            with shard_path.open("rb") as shard_file:
                header_length = int.from_bytes(shard_file.read(8), "little")
                if header_length <= 0 or header_length > shard_path.stat().st_size - 8:
                    raise ValueError(f"invalid Safetensors header length in {shard_name}")
                header = json.loads(shard_file.read(header_length).decode("utf-8"))
            header_names = set(header) - {"__metadata__"} if isinstance(header, dict) else set()
            if header_names != expected_by_shard[shard_name]:
                raise ValueError(f"Safetensors header does not match index for {shard_name}")
            for tensor_name in header_names:
                descriptor = header[tensor_name]
                if not isinstance(descriptor, dict) or not isinstance(descriptor.get("dtype"), str):
                    raise ValueError(f"invalid Safetensors tensor descriptor for {tensor_name}")
                dtype = descriptor["dtype"]
                dtype_counts[dtype] = dtype_counts.get(dtype, 0) + 1
        from models.qwen3_4b import inspect_checkpoint
        model_config, inspected_map = inspect_checkpoint(paths["architecture_config_path"],
            paths["checkpoint_index_path"], revision=MODEL_REVISION)
        actual = (model_config.num_hidden_layers, model_config.hidden_size, model_config.num_attention_heads,
                  model_config.num_key_value_heads, model_config.head_dim, model_config.intermediate_size,
                  model_config.vocab_size)
        if actual != (36, 2560, 32, 8, 128, 9728, 151936):
            raise ValueError(f"checkpoint architecture does not match the pinned layout: {actual}")
        if not model_config.tie_word_embeddings or "lm_head.weight" in inspected_map:
            raise ValueError("checkpoint does not match the configured tied-embedding layout")
        if inspected_map != weight_map:
            raise ValueError("Safetensors index differs from inspected tensor mapping")
        if dtype_counts != {"BF16": len(inspected_map)}:
            raise ValueError(f"checkpoint tensor dtypes are not all BF16: {dtype_counts}")
        return {"complete": True, "reason": "required config/tokenizer assets and indexed shard headers are present",
                "checkpoint_directory": checkpoint_dir, "shard_count": len(shard_names)}
    except Exception as exc:
        return {"complete": False, "reason": f"{type(exc).__name__}: {exc}",
                "checkpoint_directory": checkpoint_dir}


def download_checkpoint(root, config_path, output_dir, skip_download=False, *, device_backend=None):
    raw, paths = _config_paths(root, config_path)
    if raw.get("model_name") != "Qwen3-4B-Instruct-2507" or raw.get("checkpoint_revision") != MODEL_REVISION:
        raise ValueError("model config must target Qwen3-4B-Instruct-2507 at the pinned revision")
    checkpoint_dir = paths["checkpoint_path"]
    assets = checkpoint_assets_status(root, config_path)
    if skip_download:
        required = [paths[k] for k in ("architecture_config_path", "checkpoint_index_path", "tokenizer_path", "tokenizer_config_path")]
        if any(not path.is_file() for path in required):
            raise FileNotFoundError("--skip-download requires architecture, index, tokenizer and tokenizer config files")
        if not assets["complete"]:
            raise FileNotFoundError(f"--skip-download requires a complete checkpoint: {assets['reason']}")
    elif not assets["complete"]:
        from huggingface_hub import HfApi, snapshot_download
        info = HfApi().model_info(MODEL_NAME, revision=MODEL_REVISION)
        if info.sha != MODEL_REVISION:
            raise RuntimeError(f"resolved model revision {info.sha} differs from requested pin")
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        snapshot_download(repo_id=MODEL_NAME, revision=MODEL_REVISION, local_dir=str(checkpoint_dir),
                          allow_patterns=["config.json", "generation_config.json", "model.safetensors.index.json",
                                          "model-*.safetensors", "tokenizer.json", "tokenizer_config.json",
                                          "special_tokens_map.json", "vocab.json", "merges.txt"])
    index_path, arch_path = paths["checkpoint_index_path"], paths["architecture_config_path"]
    tokenizer_paths = [paths["tokenizer_path"], paths["tokenizer_config_path"]]
    if not index_path.is_file() or not arch_path.is_file() or any(not p.is_file() for p in tokenizer_paths):
        raise FileNotFoundError("checkpoint index, architecture config or tokenizer files are missing")
    weight_map = json.loads(index_path.read_text(encoding="utf-8")).get("weight_map", {})
    shards = sorted(set(weight_map.values()))
    missing = [name for name in shards if not (checkpoint_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"checkpoint shard(s) missing: {missing}")
    if any((checkpoint_dir / name).stat().st_size <= 0 for name in shards):
        raise ValueError("one or more checkpoint shards are empty")
    from models.qwen3_4b import inspect_checkpoint
    config, inspected_map = inspect_checkpoint(arch_path, index_path, revision=MODEL_REVISION)
    actual = (config.num_hidden_layers, config.hidden_size, config.num_attention_heads,
              config.num_key_value_heads, config.head_dim, config.intermediate_size, config.vocab_size)
    if actual != (36, 2560, 32, 8, 128, 9728, 151936):
        raise ValueError(f"unexpected checkpoint architecture dimensions: {actual}")
    if not config.tie_word_embeddings or "lm_head.weight" in inspected_map:
        raise ValueError("checkpoint does not match the configured tied-embedding layout")
    from safetensors import safe_open
    dtype_counts = {}
    for shard_name in shards:
        with safe_open(str(checkpoint_dir / shard_name), framework="numpy") as shard:
            for tensor_name in shard.keys():
                dtype_name = shard.get_slice(tensor_name).get_dtype()
                dtype_counts[dtype_name] = dtype_counts.get(dtype_name, 0) + 1
    if dtype_counts != {"BF16": len(inspected_map)}:
        raise ValueError(f"checkpoint tensor dtypes are not all BF16: {dtype_counts}")
    manifest = {"model": MODEL_NAME, "revision": MODEL_REVISION, "requested_execution_backend": device_backend,
                "tensor_count": len(inspected_map),
                "dtype_counts": dtype_counts,
                "shards": [{"name": n, "size_bytes": (checkpoint_dir / n).stat().st_size} for n in shards],
                "total_shard_bytes": sum((checkpoint_dir / n).stat().st_size for n in shards),
                "tokenizer_files": [{"path": str(p), "size_bytes": p.stat().st_size} for p in tokenizer_paths],
                "config": {"layers": config.num_hidden_layers, "hidden_size": config.hidden_size,
                           "query_heads": config.num_attention_heads, "kv_heads": config.num_key_value_heads,
                           "head_dim": config.head_dim, "intermediate_size": config.intermediate_size,
                           "vocab_size": config.vocab_size, "dtype": config.torch_dtype,
                           "tied_embeddings": config.tie_word_embeddings}}
    _write(output_dir / "checkpoint/checkpoint_manifest.json", manifest)
    _write(output_dir / "checkpoint/checkpoint_inspection.json", {"passed": True, **manifest})
    return manifest


def run_smoke_test(root, config_path, report_dir, replica=0, *, device_backend="tpu"):
    log = logging.getLogger("qwen3_kaggle")
    config = config_path if config_path.is_absolute() else root / config_path
    diagnostics_path = report_dir / "smoke_test/partial_diagnostics.json"
    smoke_result_path = report_dir / "smoke_test/smoke_test.json"
    load_started_at = time.time()
    load_started = time.perf_counter()
    diagnostics = {"status": "running", "started_at_epoch": load_started_at,
                   "model_load_status": "running", "model_load_duration_seconds": None,
                   "generations": []}
    if device_backend == "gpu":
        diagnostics["gpu_memory_before_model_load"] = _nvidia_smi_report()
    _write(diagnostics_path, diagnostics)
    _write(smoke_result_path, {"status": "running", "diagnostics": "partial_diagnostics.json"})
    log.info("Smoke test: initializing Qwen3-4B backend (replica=%s)", replica)
    try:
        import jax
        from models.adapters import GenerationConfig, ModelRequest
        from models.qwen3_backend import load_shared_backend
        backend = load_shared_backend(device_backend=device_backend, config_path=config, replica=replica)
    except KeyboardInterrupt:
        diagnostics.update({"status": "interrupted", "interrupted_phase": "backend_initialization",
                            "model_load_status": "interrupted",
                            "model_load_duration_seconds": time.perf_counter() - load_started,
                            "model_load_interrupted_at_epoch": time.time()})
        if device_backend == "gpu":
            diagnostics["gpu_memory_at_interruption"] = _nvidia_smi_report()
        _write(diagnostics_path, diagnostics)
        _write(smoke_result_path, {"status": "interrupted", "diagnostics": "partial_diagnostics.json"})
        log.warning("Smoke test: backend initialization interrupted after %.3f seconds",
                    diagnostics["model_load_duration_seconds"])
        raise
    except Exception as exc:
        diagnostics.update({"status": "failed", "model_load_status": "failed",
                            "model_load_duration_seconds": time.perf_counter() - load_started,
                            "model_load_error": {"type": type(exc).__name__, "message": str(exc)}})
        if device_backend == "gpu":
            diagnostics["gpu_memory_at_load_failure"] = _nvidia_smi_report()
        _write(diagnostics_path, diagnostics)
        _write(smoke_result_path, {"status": "failed", "diagnostics": "partial_diagnostics.json"})
        log.exception("Smoke test: backend initialization failed after %.3f seconds",
                      diagnostics["model_load_duration_seconds"])
        raise
    load_seconds = time.perf_counter() - load_started
    diagnostics.update({"model_load_status": "passed", "model_load_duration_seconds": load_seconds,
                        "model_load_completed_at_epoch": time.time()})
    if device_backend == "gpu":
        diagnostics["gpu_memory_after_model_load"] = _nvidia_smi_report()
    _write(diagnostics_path, diagnostics)
    log.info("Smoke test: Qwen3-4B backend initialized in %.3f seconds", load_seconds)
    generations = []
    for label in ("first", "second"):
        start = time.perf_counter()
        generation = {"run": label, "status": "running", "started_at_epoch": time.time(),
                      "generation_duration_seconds": None}
        diagnostics["generations"].append(generation)
        _write(diagnostics_path, diagnostics)
        log.info("Smoke test: starting %s generation", label)
        try:
            response = backend.generate(ModelRequest("Reply with a short greeting.", GenerationConfig(max_new_tokens=12)))
            # Wait for all asynchronous JAX work before treating this generation as complete.
            jax.effects_barrier()
            elapsed = time.perf_counter() - start
            if not isinstance(response.generated_text, str) or not response.generated_text.strip():
                raise RuntimeError(f"{label} generation returned empty text")
        except KeyboardInterrupt:
            generation.update({"status": "interrupted", "generation_duration_seconds": time.perf_counter() - start,
                               "interrupted_at_epoch": time.time()})
            diagnostics.update({"status": "interrupted", "interrupted_phase": f"generation_{label}"})
            _write(diagnostics_path, diagnostics)
            _write(smoke_result_path, {"status": "interrupted", "diagnostics": "partial_diagnostics.json"})
            log.warning("Smoke test: %s generation interrupted after %.3f seconds", label,
                        generation["generation_duration_seconds"])
            raise
        except Exception as exc:
            generation.update({"status": "failed", "generation_duration_seconds": time.perf_counter() - start,
                               "error": {"type": type(exc).__name__, "message": str(exc)}})
            if device_backend == "gpu":
                generation["gpu_memory_at_failure"] = _nvidia_smi_report()
            diagnostics.update({"status": "failed", "failed_phase": f"generation_{label}"})
            _write(diagnostics_path, diagnostics)
            _write(smoke_result_path, {"status": "failed", "diagnostics": "partial_diagnostics.json"})
            raise
        generation.update({"status": "passed", "generated_text": response.generated_text,
                           "input_tokens": response.input_tokens, "output_tokens": response.output_tokens,
                           "finish_reason": response.finish_reason, "generation_duration_seconds": elapsed,
                           "completed_at_epoch": time.time(), "metadata": response.metadata})
        if device_backend == "gpu":
            generation["gpu_memory_after_generation"] = _nvidia_smi_report()
        diagnostics["status"] = "running"
        _write(diagnostics_path, diagnostics)
        log.info("Smoke test: %s generation completed in %.3f seconds", label, elapsed)
        generations.append({"run": label, "generated_text": response.generated_text,
                            "input_tokens": response.input_tokens, "output_tokens": response.output_tokens,
                            "finish_reason": response.finish_reason, "seconds": elapsed,
                            "generation_duration_seconds": elapsed, "metadata": response.metadata})
    diagnostics.update({"status": "passed", "completed_at_epoch": time.time()})
    _write(diagnostics_path, diagnostics)
    result = {"status": "passed", "backend": backend.configuration_metadata,
              "model_load_seconds": load_seconds, "model_load_duration_seconds": load_seconds,
              "generations": generations,
              "replica": replica, "tensor_parallel": backend.execution_mode == "tensor_parallel"}
    _write(smoke_result_path, result)
    return {**result, "_backend": backend}


def run_evaluation(root, config_path, output_dir, repetitions, seed, *, backend=None, device_backend="tpu"):
    from evaluation import (EvaluationEngine, ExperimentRunner, ExperimentSpec, default_verifier_registry,
                            load_task_suite, register_task_verifiers)
    from evaluation.examples.portal_qwen import build_execution
    from models.qwen3_backend import load_shared_backend
    data = json.loads((root / EXPERIMENT_SPEC).read_text(encoding="utf-8"))
    data["experiment_id"] = "qwen3-4b-portal-pilot-" + uuid.uuid4().hex[:10]
    data["repetitions"], data["base_seed"] = repetitions, seed
    model_config = (config_path if config_path.is_absolute() else root / config_path).resolve()
    shared_backend = load_shared_backend(device_backend=device_backend, config_path=model_config)
    if backend is not None and shared_backend is not backend:
        raise RuntimeError("portal pilot did not reuse the initialized Qwen3-4B backend")
    for condition in data["conditions"]:
        condition["execution_config"]["model_config"] = str(model_config)
        condition["execution_config"]["backend"] = "qwen3"
    portal_dir = output_dir / "evaluation/portal_pilot"
    _write(portal_dir / "experiment_spec.json", data)
    verifiers = default_verifier_registry()
    suite = load_task_suite(root / "evaluation/tasks/suite.json", verifiers)
    register_task_verifiers(verifiers, suite)
    def factory(condition, trial):
        return build_execution(condition, trial, expected_platform=device_backend, model_config_path=model_config)
    spec = ExperimentSpec.from_dict(data)
    runner = ExperimentRunner(suite, EvaluationEngine(verifiers), factory, portal_dir / "recorder")
    runner.validate(spec)
    result = runner.run(spec)
    summary = {"experiment_id": result.experiment_id, "status": result.status,
               "task_ids": list(spec.task_case_ids), "conditions": [c.condition_id for c in spec.conditions],
               "planned_trials": len(spec.task_case_ids) * len(spec.conditions) * repetitions,
               "recorded_trials": len(result.trials), "result": result.to_dict()}
    _write(portal_dir / "experiment_summary.json", summary)
    return summary


def package_results(output_dir, zip_path):
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in sorted(output_dir.rglob("*")):
            if not path.is_file() or path.resolve() == zip_path.resolve():
                continue
            rel = path.relative_to(output_dir)
            if (path.suffix.lower() == ".safetensors" or
                    any(part.lower() in {"models", "model_cache", "huggingface", "compiler_cache"} for part in rel.parts) or
                    any(word in path.name.lower() for word in ("token", "credential", "secret"))):
                continue
            archive.write(path, Path("qwen3_4b_evaluation_results") / rel)
    with zipfile.ZipFile(zip_path) as archive:
        if archive.testzip() or not archive.namelist():
            raise RuntimeError("result ZIP is empty or failed integrity validation")


def run(args):
    kaggle = Path("/kaggle/working").is_dir()
    work = Path("/kaggle/working") if kaggle else Path.cwd()
    default_output = (Path("/kaggle/temp/qwen3_4b_evaluation_results")
                      if kaggle and Path("/kaggle/temp").is_dir() else work / "qwen3_4b_evaluation_results")
    out = (args.output_dir or default_output).resolve()
    zip_path = (Path("/kaggle/working/qwen3_4b_evaluation_results.zip")
                if kaggle else out.parent / (out.name + ".zip"))
    out.mkdir(parents=True, exist_ok=True)
    # The output directory is reused by Kaggle. Remove run-level markers from a
    # previous attempt so this run's ZIP cannot report an old failure/interrupt.
    for stale_marker in (
        out / "failure.json",
        out / "evaluation/portal_pilot/failure.json",
        out / "evaluation/kashmir_toy_scam/failure.json",
        out / "smoke_test/partial_diagnostics.json",
    ):
        stale_marker.unlink(missing_ok=True)
    (out / "logs").mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(out / "logs/complete_run.log", encoding="utf-8"),
                                  logging.StreamHandler(sys.stdout)], force=True)
    log = logging.getLogger("qwen3_kaggle")
    manifest = {"run_id": uuid.uuid4().hex, "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "status": "running", "mode": args.mode, "repository_url": args.repo_url,
                "requested_repo_ref": args.repo_ref, "model": MODEL_NAME, "hugging_face_revision": MODEL_REVISION,
                "requested_device_backend": args.device_backend, "model_config": str(args.model_config),
                "seed": args.seed, "repetitions": args.repetitions,
                "evaluation_scope": {"portal_pilot": "Stage 16 synthetic authorized-portal paired pilot",
                                     "kashmir_toy_scam": "Kashmir event-verifier integration experiment"},
                "portal_pilot_status": "not_run", "kashmir_toy_scam_status": "not_run"}
    _write(out / "run_manifest.json", manifest)
    _write(out / "environment/git_revision.json", {"repository_url": args.repo_url,
                                                     "requested_ref": args.repo_ref})
    (out / "README.md").write_text(
        "# Qwen3-4B OpenPTS run results\n\n"
        "This bundle contains runtime preflight, checkpoint inspection, generation smoke-test, "
        "and evaluation records produced by the single-file Kaggle runner. This bundle reports two "
        "separate evaluations: the synthetic authorized-portal paired pilot and the Kashmir toy-scam "
        "event-verifier integration experiment. The toy task is an initial integration check, not a "
        "benchmark or statistically powered result.\n\n"
        "Model weights and Hugging Face/compiler caches are intentionally excluded.\n", encoding="utf-8")
    phase, code = "repository and dependency setup", 0
    try:
        log.info("[1/7] Repository and dependency setup")
        source_work = Path("/kaggle/temp") if kaggle and Path("/kaggle/temp").is_dir() else work
        root, sha = bootstrap_repository(args, source_work)
        manifest.update({"repository_root": str(root), "resolved_repository_sha": sha})
        _write(out / "environment/git_revision.json", {"repository_url": args.repo_url,
                                                         "requested_ref": args.repo_ref, "resolved_sha": sha})
        dependencies = ensure_non_jax_dependencies(root)
        _write(out / "environment/package_versions.json", dependencies)
        phase = "accelerator selection"
        from models.device import resolve_execution_backend
        device_backend = resolve_execution_backend(args.device_backend)
        if args.model_config is None:
            model_config = root / ("configs/model/qwen3_4b_t4.json" if device_backend == "gpu"
                                   else "configs/model/qwen3_4b.json")
        else:
            model_config = args.model_config if args.model_config.is_absolute() else root / args.model_config
        model_config = model_config.resolve()
        manifest.update({"device_backend": device_backend, "model_config": str(model_config)})
        log.info("[2/7] Kaggle %s preflight", device_backend.upper())
        phase = f"{device_backend.upper()} preflight"
        if device_backend == "tpu":
            preflight = validate_tpu(out, root=root, config_path=model_config)
        else:
            preflight = validate_gpu(out, root=root, config_path=model_config)
        manifest.update({"device_backend": device_backend, "mesh_topology": preflight["mesh_shape"],
                         "jax_version": preflight["packages"]["jax"], "jaxlib_version": preflight["packages"]["jaxlib"]})
        if args.mode == "preflight":
            manifest["status"] = "preflight_passed"
        else:
            log.info("[3/7] Qwen3-4B checkpoint download and validation")
            phase = "checkpoint download and validation"
            checkpoint = download_checkpoint(root, model_config, out, args.skip_download,
                                             device_backend=device_backend)
            manifest["checkpoint_summary"] = checkpoint
            if args.mode in ("smoke", "evaluation", "full"):
                log.info("[4/7] Model load and generation smoke test")
                phase = "model load and smoke test"
                smoke = run_smoke_test(root, model_config, out, device_backend=device_backend)
                shared_backend = smoke.pop("_backend", None)
                manifest["smoke_test_status"] = smoke["status"]
            if args.mode in ("evaluation", "full"):
                log.info("[5/7] OpenPTS evaluation: synthetic authorized-portal pilot")
                phase = "portal pilot"
                try:
                    evaluation = run_evaluation(root, model_config, out, args.repetitions, args.seed,
                                                backend=shared_backend, device_backend=device_backend)
                    manifest["portal_pilot_status"], manifest["portal_pilot_summary"] = evaluation["status"], evaluation
                    if evaluation["status"] != "completed":
                        code = 1
                except Exception as portal_exc:
                    code = 1
                    portal_failure = {"phase": phase, "error_type": type(portal_exc).__name__,
                                      "message": str(portal_exc), "traceback": traceback.format_exc()}
                    manifest["portal_pilot_status"] = "failed"
                    manifest["portal_pilot_failure"] = portal_failure
                    _write(out / "evaluation/portal_pilot/failure.json", portal_failure)
                    log.exception("Authorized-portal pilot failed; continuing to the toy task")
                log.info("[6/7] Kashmir toy scam evaluation")
                phase = "Kashmir toy scam evaluation"
                try:
                    from evaluation.kashmir_toy_scam import run_toy_scam_evaluation
                    toy = run_toy_scam_evaluation(root, out, backend=shared_backend,
                        model_config_path=model_config, repetitions=args.repetitions, base_seed=args.seed,
                        device_backend=device_backend)
                    manifest["kashmir_toy_scam_status"] = toy["status"]
                    manifest["kashmir_toy_scam_summary"] = toy
                    if toy["status"] != "completed":
                        code = 1
                except Exception as toy_exc:
                    code = 1
                    toy_failure = {"phase": phase, "error_type": type(toy_exc).__name__,
                                   "message": str(toy_exc), "traceback": traceback.format_exc()}
                    manifest["kashmir_toy_scam_status"] = "failed"
                    manifest["kashmir_toy_scam_failure"] = toy_failure
                    _write(out / "evaluation/kashmir_toy_scam/failure.json", toy_failure)
                    log.exception("Kashmir toy scam evaluation failed")
            manifest["status"] = "completed" if code == 0 else "completed_with_trial_errors"
    except KeyboardInterrupt:
        code = 130
        log.warning("Run interrupted during %s", phase)
        failure = {"phase": phase, "error_type": "KeyboardInterrupt",
                   "message": "Run interrupted by user", "traceback": traceback.format_exc()}
        manifest.update({"status": "interrupted", "failure": failure})
        if phase == "model load and smoke test":
            manifest["smoke_test_status"] = "interrupted"
        if args.mode in ("evaluation", "full") and manifest.get("portal_pilot_status") == "not_run":
            manifest["portal_pilot_status"] = "blocked"
        if args.mode in ("evaluation", "full") and manifest.get("kashmir_toy_scam_status") == "not_run":
            manifest["kashmir_toy_scam_status"] = "blocked"
            manifest["kashmir_toy_scam_failure"] = {"blocked_by_phase": phase,
                                                     "reason": "Run interrupted before this evaluation started"}
        _write(out / "failure.json", failure)
    except Exception as exc:
        code = 1
        log.exception("Run failed during %s", phase)
        failure = {"phase": phase, "error_type": type(exc).__name__, "message": str(exc),
                   "traceback": traceback.format_exc()}
        manifest.update({"status": "failed", "failure": failure})
        if args.mode in ("evaluation", "full") and manifest.get("portal_pilot_status") == "not_run":
            manifest["portal_pilot_status"] = "blocked"
        if args.mode in ("evaluation", "full") and manifest.get("kashmir_toy_scam_status") == "not_run":
            manifest["kashmir_toy_scam_status"] = "blocked"
            manifest["kashmir_toy_scam_failure"] = {"blocked_by_phase": phase, "reason": str(exc)}
        _write(out / "failure.json", failure)
    finally:
        manifest["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        _write(out / "run_manifest.json", manifest)
        try:
            log.info("[7/7] Package downloadable results")
            package_results(out, zip_path)
            log.info("Result artifact: %s (%d bytes)", zip_path, zip_path.stat().st_size)
            try:
                from IPython.display import FileLink, display
                display(FileLink(str(zip_path)))
            except ImportError:
                pass
        except Exception:
            code = 1
            manifest["status"] = "artifact_packaging_failed"
            manifest["artifact_failure"] = traceback.format_exc()
            _write(out / "run_manifest.json", manifest)
            log.exception("Could not create results ZIP")
    return code


def main(argv=None):
    args = parse_args(argv)
    if args.repetitions < 1:
        raise SystemExit("--repetitions must be at least 1")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
