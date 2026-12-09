"""Fast, hardware-free coverage for the standalone Kaggle runner."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
from unittest import mock
import zipfile

import pytest


RUNNER_PATH = Path(__file__).resolve().parents[1] / "scripts/kaggle/run_qwen3_4b_evaluation.py"
SPEC = importlib.util.spec_from_file_location("qwen3_4b_kaggle_runner", RUNNER_PATH)
runner = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = runner
SPEC.loader.exec_module(runner)


def _args(tmp_path, mode="full"):
    return runner.parse_args(["--mode", mode, "--output-dir", str(tmp_path / "results")])


def _fake_jax(count=8, device_error=None):
    jax = ModuleType("jax")
    jax.__version__ = "test-jax"
    jax.process_count = lambda: 1
    jax.process_index = lambda: 0
    devices = [SimpleNamespace(id=i, platform="tpu", device_kind="fake TPU", process_index=0, coords=(i,)) for i in range(count)]
    if device_error:
        jax.devices = mock.Mock(side_effect=device_error)
    else:
        jax.devices = lambda platform=None: devices
    jax.local_devices = lambda backend=None: devices
    return jax, devices


def _jax_modules(count=8, device_error=None):
    jax, devices = _fake_jax(count, device_error)
    jnp = ModuleType("jax.numpy")
    jnp.float32 = "float32"
    jnp.arange = lambda n, dtype=None: list(range(n))
    jnp.array = lambda x: x
    jnp.sum = lambda a, axis=None: [6, 22]
    jnp.reshape = lambda a, shape: a
    jax.numpy = jnp
    jax.device_put = lambda x, sharding: x
    jax.jit = lambda f: f
    return jax, jnp, devices


def _write_complete_checkpoint(root):
    checkpoint = root / "models/qwen3-4b"
    checkpoint.mkdir(parents=True, exist_ok=True)
    config = root / "configs/model/qwen3_4b.json"
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text(json.dumps({"model_name": "Qwen3-4B-Instruct-2507",
        "checkpoint_revision": runner.MODEL_REVISION, "checkpoint_path": "models/qwen3-4b",
        "tokenizer_path": "models/qwen3-4b/tokenizer.json",
        "tokenizer_config_path": "models/qwen3-4b/tokenizer_config.json",
        "architecture_config_path": "models/qwen3-4b/config.json",
        "checkpoint_index_path": "models/qwen3-4b/model.safetensors.index.json"}), encoding="utf-8")
    (checkpoint / "config.json").write_text(json.dumps({"model_type": "qwen3", "num_hidden_layers": 36,
        "hidden_size": 2560, "num_attention_heads": 32, "num_key_value_heads": 8,
        "intermediate_size": 9728, "vocab_size": 151936, "tie_word_embeddings": True}), encoding="utf-8")
    (checkpoint / "tokenizer.json").write_text("{}", encoding="utf-8")
    (checkpoint / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    tensor_name, shard_name = "model.embed_tokens.weight", "model-00001.safetensors"
    (checkpoint / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {tensor_name: shard_name}}), encoding="utf-8")
    header = json.dumps({tensor_name: {"dtype": "BF16", "shape": [1], "data_offsets": [0, 2]}}).encode()
    (checkpoint / shard_name).write_bytes(len(header).to_bytes(8, "little") + header + b"\0\0")
    return config, checkpoint, tensor_name, shard_name


def _patch_tpu_modules(count=4):
    jax, jnp, devices = _jax_modules(count)
    sharding = ModuleType("jax.sharding")
    sharding.NamedSharding = object
    sharding.PartitionSpec = lambda *args: args
    mesh_mod = ModuleType("distributed.tpu_mesh")
    mesh_mod.create_inference_mesh = mock.Mock(side_effect=AssertionError("mesh should not be reached"))
    mesh_mod.select_replica_mesh = mock.Mock()
    model_mod = ModuleType("models.qwen3_4b")
    class Config:
        num_hidden_layers, hidden_size, num_attention_heads = 36, 2560, 32
        num_key_value_heads, head_dim, intermediate_size, vocab_size = 8, 128, 9728, 151936
        tie_word_embeddings = True
    model_mod.inspect_checkpoint = lambda _config, index, revision=None: (
        Config(), json.loads(Path(index).read_text(encoding="utf-8"))["weight_map"])
    return {"jax": jax, "jax.numpy": jnp, "jax.sharding": sharding,
            "distributed.tpu_mesh": mesh_mod, "models.qwen3_4b": model_mod}, devices


def _smoke_test_modules(tmp_path, *, interrupt_initialization=False, interrupt_generation=False):
    events = []
    jax = ModuleType("jax")
    jax.effects_barrier = lambda: events.append("effects_barrier")

    adapters = ModuleType("models.adapters")
    class GenerationConfig:
        def __init__(self, **kwargs): self.kwargs = kwargs
    class ModelRequest:
        def __init__(self, prompt, generation): self.prompt, self.generation = prompt, generation
    adapters.GenerationConfig, adapters.ModelRequest = GenerationConfig, ModelRequest

    class Backend:
        configuration_metadata = {"backend": "test"}
        execution_mode = "tensor_parallel"
        def generate(self, _request):
            events.append("generate")
            if interrupt_generation: raise KeyboardInterrupt()
            return SimpleNamespace(generated_text="hello", input_tokens=3, output_tokens=2,
                                   finish_reason="stop", metadata={})

    backend = Backend()
    qwen_backend = ModuleType("models.qwen3_backend")
    def load_shared_backend(**kwargs):
        events.append("load_backend")
        if interrupt_initialization: raise KeyboardInterrupt()
        return backend
    qwen_backend.load_shared_backend = load_shared_backend
    modules = {"jax": jax, "models.adapters": adapters, "models.qwen3_backend": qwen_backend}
    return modules, events, backend


def test_cli_defaults_to_full_and_accepts_options(tmp_path):
    args = runner.parse_args([])
    assert args.mode == "full"
    assert args.repo_ref == runner.DEFAULT_REPO_REF
    assert args.device_backend == "tpu"
    assert args.model_config is None
    selected = runner.parse_args(["--mode", "smoke", "--repetitions", "3", "--seed", "7", "--skip-download"])
    assert (selected.mode, selected.repetitions, selected.seed, selected.skip_download) == ("smoke", 3, 7, True)


@pytest.mark.parametrize("config_name", ("qwen3_4b.json", "qwen3_4b_t4.json"))
def test_qwen3_4b_profiles_fit_original_kashmir_agent_context(config_name):
    config_path = Path(__file__).resolve().parents[1] / "configs/model" / config_name
    config = json.loads(config_path.read_text(encoding="utf-8"))
    assert config["max_context_length"] >= 8192
    assert config["kv_cache_capacity"] >= 8192


def test_gpu_smoke_selects_t4_config_and_propagates_backend(tmp_path):
    args = runner.parse_args(["--mode", "smoke", "--device-backend", "gpu",
                              "--output-dir", str(tmp_path / "results")])
    stale_partial = args.output_dir / "smoke_test/partial_diagnostics.json"
    stale_partial.parent.mkdir(parents=True)
    stale_partial.write_text('{"status":"interrupted"}', encoding="utf-8")
    (args.output_dir / "failure.json").write_text('{"phase":"old TPU preflight"}', encoding="utf-8")
    root = tmp_path / "repo"
    root.mkdir()
    backend = object()
    selected = {}

    def preflight(_out, **kwargs):
        selected["preflight_config"] = kwargs["config_path"]
        return {"mesh_shape": {"replica": 1, "model": 2}, "packages": {"jax": "x", "jaxlib": "x"}}

    def download(_root, config, _out, _skip, **kwargs):
        selected["download_config"] = config
        selected["download_backend"] = kwargs["device_backend"]
        return {}

    def smoke(_root, config, _out, **kwargs):
        selected["smoke_config"] = config
        selected["smoke_backend"] = kwargs["device_backend"]
        return {"status": "passed", "_backend": backend}

    with mock.patch("models.device.resolve_execution_backend", return_value="gpu"), \
            mock.patch.object(runner, "bootstrap_repository", return_value=(root, runner.DEFAULT_REPO_REF)), \
            mock.patch.object(runner, "ensure_non_jax_dependencies", return_value={"before": {}, "after": {}}), \
            mock.patch.object(runner, "validate_gpu", side_effect=preflight), \
            mock.patch.object(runner, "download_checkpoint", side_effect=download), \
            mock.patch.object(runner, "run_smoke_test", side_effect=smoke):
        assert runner.run(args) == 0
    expected = (root / "configs/model/qwen3_4b_t4.json").resolve()
    assert selected == {"preflight_config": expected, "download_config": expected,
                        "download_backend": "gpu", "smoke_config": expected, "smoke_backend": "gpu"}
    assert not stale_partial.exists()
    assert not (args.output_dir / "failure.json").exists()
    with zipfile.ZipFile(args.output_dir.resolve().parent / (args.output_dir.name + ".zip")) as zf:
        assert "qwen3_4b_evaluation_results/failure.json" not in zf.namelist()
        assert "qwen3_4b_evaluation_results/smoke_test/partial_diagnostics.json" not in zf.namelist()
    manifest = json.loads((args.output_dir.resolve() / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["device_backend"] == "gpu" and manifest["model_config"] == str(expected)


def test_preflight_exception_is_failed_in_manifest_even_if_zip_succeeds(tmp_path):
    args = runner.parse_args(["--mode", "preflight", "--device-backend", "gpu",
                              "--output-dir", str(tmp_path / "results")])
    root = tmp_path / "repo"
    root.mkdir()
    with mock.patch("models.device.resolve_execution_backend", return_value="gpu"), \
            mock.patch.object(runner, "bootstrap_repository", return_value=(root, runner.DEFAULT_REPO_REF)), \
            mock.patch.object(runner, "ensure_non_jax_dependencies", return_value={"before": {}, "after": {}}), \
            mock.patch.object(runner, "validate_gpu", side_effect=RuntimeError("collective validation failed")):
        assert runner.run(args) == 1
    archive = args.output_dir.resolve().parent / (args.output_dir.name + ".zip")
    assert archive.is_file()
    with zipfile.ZipFile(archive) as zf:
        manifest = json.loads(zf.read("qwen3_4b_evaluation_results/run_manifest.json"))
        assert manifest["status"] == "failed"
        assert manifest["failure"]["phase"] == "GPU preflight"
        assert manifest["failure"]["message"] == "collective validation failed"


def test_repository_discovery_and_checkout_ref_validation(tmp_path):
    root = tmp_path / "repo"
    (root / "models").mkdir(parents=True)
    (root / "pyproject.toml").write_text("", encoding="utf-8")
    (root / "models/qwen3_4b.py").write_text("", encoding="utf-8")
    assert runner.discover_repository(root) == root
    args = _args(tmp_path)
    with mock.patch.object(runner, "discover_repository", return_value=root), \
            mock.patch.object(runner.subprocess, "run", return_value=SimpleNamespace(stdout=runner.DEFAULT_REPO_REF + "\n")):
        found, sha = runner.bootstrap_repository(args, tmp_path)
    assert found == root.resolve() and sha == runner.DEFAULT_REPO_REF
    assert str(root.resolve()) in sys.path


def test_repository_bootstrap_clones_and_checks_out_requested_revision(tmp_path):
    args = _args(tmp_path)
    work = tmp_path / "working"
    sha = runner.DEFAULT_REPO_REF
    with mock.patch.object(runner, "discover_repository", return_value=None), \
            mock.patch.object(runner.subprocess, "run", side_effect=[None, None, None,
                                                                       SimpleNamespace(stdout=sha + "\n")]) as git:
        root, actual = runner.bootstrap_repository(args, work)
    assert actual == sha
    assert git.call_args_list[0].args[0][:3] == ["git", "clone", "--filter=blob:none"]
    assert git.call_args_list[1].args[0][-1] == sha
    assert git.call_args_list[2].args[0][-2:] == ["--detach", "FETCH_HEAD"]


@pytest.mark.parametrize("count,error,match", [
    (8, RuntimeError("TPU backend unavailable"), "unavailable"),
    (4, None, "eight addressable TPU"),
])
def test_preflight_fails_when_tpu_is_unavailable_or_insufficient(tmp_path, count, error, match):
    jax, jnp, _ = _jax_modules(count, error)
    sharding = ModuleType("jax.sharding")
    sharding.NamedSharding = object
    sharding.PartitionSpec = lambda *args: args
    mesh_mod = ModuleType("distributed.tpu_mesh")
    mesh_mod.create_inference_mesh = mock.Mock(side_effect=AssertionError("must fail before mesh"))
    mesh_mod.select_replica_mesh = mock.Mock()
    with mock.patch.object(runner.shutil, "disk_usage", return_value=SimpleNamespace(total=10**12, free=10**12)), \
            mock.patch.dict(sys.modules, {"jax": jax, "jax.numpy": jnp, "jax.sharding": sharding,
                                          "distributed.tpu_mesh": mesh_mod}):
        with pytest.raises((RuntimeError, Exception), match=match):
            runner.validate_tpu(tmp_path, minimum_disk_bytes=0)


def test_disk_preflight_accepts_complete_checkpoint_without_download_reserve(tmp_path):
    config_path, checkpoint, _, _ = _write_complete_checkpoint(tmp_path)
    modules, _ = _patch_tpu_modules(count=4)
    usage_path = tmp_path / "usage-path"
    with mock.patch.dict(sys.modules, modules), \
            mock.patch.object(runner.shutil, "disk_usage", return_value=SimpleNamespace(total=10**12, free=1)) as usage:
        with pytest.raises(RuntimeError, match="eight addressable TPU"):
            runner.validate_tpu(tmp_path / "report", root=tmp_path, config_path=config_path)
    usage.assert_called_once_with(checkpoint)
    report = json.loads((tmp_path / "report/preflight/runtime_report.json").read_text(encoding="utf-8"))
    assert report["disk"]["checkpoint_state"] == "complete"
    assert report["disk"]["required_free_bytes"] == 0
    assert report["disk"]["checked_path"] == str(checkpoint)


def test_disk_preflight_requires_download_space_for_incomplete_checkpoint(tmp_path):
    config_path, checkpoint, _tensor_name, shard_name = _write_complete_checkpoint(tmp_path)
    (checkpoint / shard_name).unlink()
    modules, _ = _patch_tpu_modules(count=4)
    with mock.patch.dict(sys.modules, modules), \
            mock.patch.object(runner.shutil, "disk_usage", return_value=SimpleNamespace(total=10**12, free=1)) as usage:
        with pytest.raises(RuntimeError, match="insufficient disk"):
            runner.validate_tpu(tmp_path / "report", root=tmp_path, config_path=config_path)
    usage.assert_called_once_with(checkpoint)
    report = json.loads((tmp_path / "report/preflight/runtime_report.json").read_text(encoding="utf-8"))
    assert report["disk"]["checkpoint_state"] == "missing_or_incomplete"
    assert report["disk"]["required_free_bytes"] == runner.MIN_DISK_BYTES
    assert "shard is missing" in report["disk"]["checkpoint_reason"]


def test_preflight_fails_when_mesh_construction_fails(tmp_path):
    jax, jnp, _ = _jax_modules()
    sharding = ModuleType("jax.sharding")
    sharding.NamedSharding = object
    sharding.PartitionSpec = lambda *args: args
    mesh_mod = ModuleType("distributed.tpu_mesh")
    mesh_mod.create_inference_mesh = mock.Mock(side_effect=ValueError("mesh construction failed"))
    mesh_mod.select_replica_mesh = mock.Mock()
    with mock.patch.object(runner.shutil, "disk_usage", return_value=SimpleNamespace(total=10**12, free=10**12)), \
            mock.patch.dict(sys.modules, {"jax": jax, "jax.numpy": jnp, "jax.sharding": sharding,
                                          "distributed.tpu_mesh": mesh_mod}):
        with pytest.raises(ValueError, match="mesh construction failed"):
            runner.validate_tpu(tmp_path, minimum_disk_bytes=0)


def test_dependency_validation_never_changes_jax(tmp_path):
    before = {"jax": "0.9", "jaxlib": "0.9"}
    with mock.patch.object(runner, "package_versions", return_value=before), \
            mock.patch.object(runner.importlib.util, "find_spec", return_value=object()), \
            mock.patch.object(runner.subprocess, "run") as pip:
        report = runner.ensure_non_jax_dependencies(tmp_path)
    pip.assert_not_called()
    assert report["jax_replaced"] is False and report["after"] == before


def test_missing_jax_dependency_stops_without_installing(tmp_path):
    with mock.patch.object(runner, "package_versions", return_value={"jax": "0.9", "jaxlib": "0.9"}), \
            mock.patch.object(runner.importlib.util, "find_spec", side_effect=lambda n: None if n == "safetensors" else object()), \
            mock.patch.object(runner.subprocess, "run") as pip:
        runner.ensure_non_jax_dependencies(tmp_path)
        assert pip.call_args.args[0][5:] == ["safetensors==0.7.0"]


def test_checkpoint_validation_rejects_missing_index_and_shard(tmp_path):
    root = tmp_path
    config = root / "configs/model/qwen3_4b.json"
    config.parent.mkdir(parents=True)
    (root / "models/qwen3-4b").mkdir(parents=True)
    raw = {"model_name": "Qwen3-4B-Instruct-2507", "checkpoint_revision": runner.MODEL_REVISION,
           "checkpoint_path": "models/qwen3-4b", "tokenizer_path": "models/qwen3-4b/tokenizer.json",
           "tokenizer_config_path": "models/qwen3-4b/tokenizer_config.json",
           "architecture_config_path": "models/qwen3-4b/config.json",
           "checkpoint_index_path": "models/qwen3-4b/model.safetensors.index.json"}
    config.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="architecture, index"):
        runner.download_checkpoint(root, config.relative_to(root), tmp_path / "out", skip_download=True)
    checkpoint = root / "models/qwen3-4b"
    for name in ("tokenizer.json", "tokenizer_config.json"):
        (checkpoint / name).write_text("{}", encoding="utf-8")
    (checkpoint / "config.json").write_text(json.dumps({"model_type": "qwen3", "num_hidden_layers": 36,
        "hidden_size": 2560, "num_attention_heads": 32, "num_key_value_heads": 8,
        "intermediate_size": 9728, "vocab_size": 151936, "tie_word_embeddings": True}), encoding="utf-8")
    (checkpoint / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"x": "missing.safetensors"}}), encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="shard"):
        runner.download_checkpoint(root, config.relative_to(root), tmp_path / "out", skip_download=True)


def test_smoke_failure_prevents_evaluation_and_packages_partial_output(tmp_path):
    args = _args(tmp_path)
    root = tmp_path / "repo"
    root.mkdir()
    out = args.output_dir.resolve()
    def setup(*_):
        return root, runner.DEFAULT_REPO_REF
    with mock.patch.object(runner, "bootstrap_repository", side_effect=setup), \
            mock.patch.object(runner, "ensure_non_jax_dependencies", return_value={"before": {}, "after": {}}), \
            mock.patch.object(runner, "validate_tpu", return_value={"mesh_shape": {"replica": 2, "model": 4}, "packages": {"jax": "x", "jaxlib": "x"}}), \
            mock.patch.object(runner, "download_checkpoint", return_value={"passed": True}), \
            mock.patch.object(runner, "run_smoke_test", side_effect=RuntimeError("empty output")), \
            mock.patch.object(runner, "run_evaluation") as evaluation:
        assert runner.run(args) == 1
    evaluation.assert_not_called()
    assert (out / "checkpoint" if (out / "checkpoint").exists() else out / "run_manifest.json").exists()
    with zipfile.ZipFile(out.parent / (out.name + ".zip")) as zf:
        assert "qwen3_4b_evaluation_results/failure.json" in zf.namelist()


def test_evaluation_failure_preserves_prior_smoke_results(tmp_path):
    args = _args(tmp_path)
    root = tmp_path / "repo"
    root.mkdir()
    def smoke(_root, _config, out, **_kwargs):
        runner._write(out / "smoke_test/smoke_test.json", {"status": "passed"})
        return {"status": "passed"}
    with mock.patch.object(runner, "bootstrap_repository", return_value=(root, runner.DEFAULT_REPO_REF)), \
            mock.patch.object(runner, "ensure_non_jax_dependencies", return_value={"before": {}, "after": {}}), \
            mock.patch.object(runner, "validate_tpu", return_value={"mesh_shape": {"replica": 2, "model": 4}, "packages": {"jax": "x", "jaxlib": "x"}}), \
            mock.patch.object(runner, "download_checkpoint", return_value={}), \
            mock.patch.object(runner, "run_smoke_test", side_effect=smoke), \
            mock.patch.object(runner, "run_evaluation", side_effect=RuntimeError("eval error")):
        assert runner.run(args) == 1
    archive = args.output_dir.resolve().parent / (args.output_dir.name + ".zip")
    with zipfile.ZipFile(archive) as zf:
        names = zf.namelist()
        assert "qwen3_4b_evaluation_results/smoke_test/smoke_test.json" in names
        assert "qwen3_4b_evaluation_results/evaluation/portal_pilot/failure.json" in names
        assert "qwen3_4b_evaluation_results/evaluation/kashmir_toy_scam/failure.json" in names


def test_archive_after_success_and_failure_excludes_weights_and_credentials(tmp_path):
    out = tmp_path / "result"
    out.mkdir()
    (out / "run_manifest.json").write_text("{}", encoding="utf-8")
    (out / "logs").mkdir()
    (out / "logs/complete_run.log").write_text("ok", encoding="utf-8")
    (out / "weights.safetensors").write_bytes(b"weights")
    (out / "hf_token.txt").write_text("hf_secret", encoding="utf-8")
    archive = tmp_path / "result.zip"
    runner.package_results(out, archive)
    with zipfile.ZipFile(archive) as zf:
        names = zf.namelist()
        assert "qwen3_4b_evaluation_results/run_manifest.json" in names
        assert "qwen3_4b_evaluation_results/logs/complete_run.log" in names
        assert not any("safetensors" in n or "hf_token" in n for n in names)
        assert zf.testzip() is None
    (out / "failure.json").write_text('{"phase":"test"}', encoding="utf-8")
    runner.package_results(out, archive)
    with zipfile.ZipFile(archive) as zf:
        assert "qwen3_4b_evaluation_results/failure.json" in zf.namelist()


def test_skip_download_requires_all_assets_before_loader(tmp_path):
    config = tmp_path / "configs/q.json"
    config.parent.mkdir()
    models = tmp_path / "models/q"
    models.mkdir(parents=True)
    raw = {"model_name": "Qwen3-4B-Instruct-2507", "checkpoint_revision": runner.MODEL_REVISION,
           "checkpoint_path": "models/q", "tokenizer_path": "models/q/tokenizer.json",
           "tokenizer_config_path": "models/q/tokenizer_config.json", "architecture_config_path": "models/q/config.json",
           "checkpoint_index_path": "models/q/model.safetensors.index.json"}
    config.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="--skip-download"):
        runner.download_checkpoint(tmp_path, config.relative_to(tmp_path), tmp_path / "out", skip_download=True)


def test_complete_checkpoint_is_validated_without_redownloading(tmp_path):
    config_path, _checkpoint, tensor_name, shard_name = _write_complete_checkpoint(tmp_path)
    mapping = {tensor_name: shard_name}

    class Slice:
        def get_dtype(self):
            return "BF16"

    class SafeFile:
        def __enter__(self): return self
        def __exit__(self, *_): pass
        def keys(self): return list(mapping)
        def get_slice(self, _): return Slice()

    class FakeConfig:
        num_hidden_layers, hidden_size, num_attention_heads = 36, 2560, 32
        num_key_value_heads, head_dim, intermediate_size, vocab_size = 8, 128, 9728, 151936
        tie_word_embeddings, torch_dtype = True, "bfloat16"

    model_module = ModuleType("models.qwen3_4b")
    model_module.inspect_checkpoint = mock.Mock(return_value=(FakeConfig(), mapping))
    st_module = ModuleType("safetensors")
    st_module.safe_open = lambda *_args, **_kwargs: SafeFile()
    hub = ModuleType("huggingface_hub")
    hub.HfApi = mock.Mock(side_effect=AssertionError("complete checkpoint must not query Hugging Face"))
    hub.snapshot_download = mock.Mock(side_effect=AssertionError("complete checkpoint must not be downloaded again"))
    with mock.patch.dict(sys.modules, {"models.qwen3_4b": model_module, "safetensors": st_module,
                                       "huggingface_hub": hub}):
        report = runner.download_checkpoint(tmp_path, config_path.relative_to(tmp_path), tmp_path / "out")
    assert report["revision"] == runner.MODEL_REVISION
    assert report["dtype_counts"] == {"BF16": 1}
    assert model_module.inspect_checkpoint.called
    hub.snapshot_download.assert_not_called()
    assert (tmp_path / "out/checkpoint/checkpoint_inspection.json").is_file()


def test_smoke_test_logs_phases_barriers_and_records_durations_incrementally(tmp_path, caplog):
    modules, events, backend = _smoke_test_modules(tmp_path)
    with mock.patch.dict(sys.modules, modules):
        result = runner.run_smoke_test(tmp_path, Path("model.json"), tmp_path / "output")
    diagnostics = json.loads((tmp_path / "output/smoke_test/partial_diagnostics.json").read_text(encoding="utf-8"))
    assert result["_backend"] is backend
    assert diagnostics["status"] == "passed"
    assert diagnostics["model_load_status"] == "passed"
    assert diagnostics["model_load_duration_seconds"] >= 0
    assert [item["status"] for item in diagnostics["generations"]] == ["passed", "passed"]
    assert all(item["generation_duration_seconds"] >= 0 for item in diagnostics["generations"])
    assert events == ["load_backend", "generate", "effects_barrier", "generate", "effects_barrier"]
    assert "initializing Qwen3-4B backend" in caplog.text
    assert "initialized in" in caplog.text
    assert "starting first generation" in caplog.text and "first generation completed" in caplog.text
    assert "starting second generation" in caplog.text and "second generation completed" in caplog.text


def test_smoke_generation_interrupt_is_never_recorded_as_passed(tmp_path):
    modules, events, _backend = _smoke_test_modules(tmp_path, interrupt_generation=True)
    with mock.patch.dict(sys.modules, modules):
        with pytest.raises(KeyboardInterrupt):
            runner.run_smoke_test(tmp_path, Path("model.json"), tmp_path / "output")
    diagnostics = json.loads((tmp_path / "output/smoke_test/partial_diagnostics.json").read_text(encoding="utf-8"))
    smoke = json.loads((tmp_path / "output/smoke_test/smoke_test.json").read_text(encoding="utf-8"))
    assert diagnostics["status"] == "interrupted"
    assert diagnostics["interrupted_phase"] == "generation_first"
    assert diagnostics["generations"][0]["status"] == "interrupted"
    assert diagnostics["generations"][0]["generation_duration_seconds"] >= 0
    assert smoke["status"] == "interrupted"
    assert events == ["load_backend", "generate"]


def test_smoke_backend_initialization_interrupt_preserves_partial_diagnostics(tmp_path):
    modules, events, _backend = _smoke_test_modules(tmp_path, interrupt_initialization=True)
    with mock.patch.dict(sys.modules, modules):
        with pytest.raises(KeyboardInterrupt):
            runner.run_smoke_test(tmp_path, Path("model.json"), tmp_path / "output")
    diagnostics = json.loads((tmp_path / "output/smoke_test/partial_diagnostics.json").read_text(encoding="utf-8"))
    smoke = json.loads((tmp_path / "output/smoke_test/smoke_test.json").read_text(encoding="utf-8"))
    assert diagnostics["status"] == "interrupted"
    assert diagnostics["interrupted_phase"] == "backend_initialization"
    assert diagnostics["model_load_status"] == "interrupted"
    assert diagnostics["model_load_duration_seconds"] >= 0
    assert diagnostics["generations"] == []
    assert smoke["status"] == "interrupted"
    assert events == ["load_backend"]


def test_runner_catches_smoke_interrupt_marks_manifest_and_packages_partial_diagnostics(tmp_path):
    args = _args(tmp_path)
    root = tmp_path / "repo"
    root.mkdir()
    out = args.output_dir.resolve()
    def interrupt_smoke(_root, _config, report_dir, **_kwargs):
        runner._write(report_dir / "smoke_test/partial_diagnostics.json", {
            "status": "interrupted", "interrupted_phase": "generation_first",
            "generations": [{"run": "first", "status": "interrupted"}]})
        raise KeyboardInterrupt()
    with mock.patch.object(runner, "bootstrap_repository", return_value=(root, runner.DEFAULT_REPO_REF)), \
            mock.patch.object(runner, "ensure_non_jax_dependencies", return_value={"before": {}, "after": {}}), \
            mock.patch.object(runner, "validate_tpu", return_value={"mesh_shape": {"replica": 2, "model": 4}, "packages": {"jax": "x", "jaxlib": "x"}}), \
            mock.patch.object(runner, "download_checkpoint", return_value={}), \
            mock.patch.object(runner, "run_smoke_test", side_effect=interrupt_smoke), \
            mock.patch.object(runner, "run_evaluation") as evaluation:
        assert runner.run(args) == 130
    evaluation.assert_not_called()
    archive = out.parent / (out.name + ".zip")
    with zipfile.ZipFile(archive) as zf:
        manifest = json.loads(zf.read("qwen3_4b_evaluation_results/run_manifest.json"))
        partial = json.loads(zf.read("qwen3_4b_evaluation_results/smoke_test/partial_diagnostics.json"))
        assert manifest["status"] == "interrupted"
        assert manifest["smoke_test_status"] == "interrupted"
        assert manifest["portal_pilot_status"] == "blocked"
        assert manifest["kashmir_toy_scam_status"] == "blocked"
        assert partial["generations"][0]["status"] == "interrupted"


def test_preflight_mode_packages_success_without_checkpoint_download(tmp_path):
    args = _args(tmp_path, "preflight")
    root = tmp_path / "repo"
    root.mkdir()
    preflight = {"mesh_shape": {"replica": 2, "model": 4}, "packages": {"jax": "x", "jaxlib": "x"}}
    with mock.patch.object(runner, "bootstrap_repository", return_value=(root, runner.DEFAULT_REPO_REF)), \
            mock.patch.object(runner, "ensure_non_jax_dependencies", return_value={"before": {}, "after": {}}), \
            mock.patch.object(runner, "validate_tpu", return_value=preflight), \
            mock.patch.object(runner, "download_checkpoint") as download:
        assert runner.run(args) == 0
    download.assert_not_called()
    archive = args.output_dir.resolve().parent / (args.output_dir.name + ".zip")
    with zipfile.ZipFile(archive) as zf:
        assert zf.testzip() is None
        manifest = json.loads(zf.read("qwen3_4b_evaluation_results/run_manifest.json"))
        assert manifest["status"] == "preflight_passed"


def test_individual_trial_records_survive_packaging(tmp_path):
    out = tmp_path / "results"
    trials = out / "evaluation/recorder/run/trials"
    (trials / "good").mkdir(parents=True)
    (trials / "bad").mkdir(parents=True)
    (trials / "good/trial_result.json").write_text('{"status":"completed"}', encoding="utf-8")
    (trials / "bad/trial_result.json").write_text('{"status":"error","failure":"mock"}', encoding="utf-8")
    archive = tmp_path / "trials.zip"
    runner.package_results(out, archive)
    with zipfile.ZipFile(archive) as zf:
        assert "qwen3_4b_evaluation_results/evaluation/recorder/run/trials/good/trial_result.json" in zf.namelist()
        assert "qwen3_4b_evaluation_results/evaluation/recorder/run/trials/bad/trial_result.json" in zf.namelist()


def test_full_runner_executes_both_evaluations_with_the_smoke_backend_and_one_zip(tmp_path):
    args = _args(tmp_path)
    root = tmp_path / "repo"
    root.mkdir()
    backend = object()

    def portal(*call_args, **kwargs):
        assert kwargs["backend"] is backend
        runner._write(args.output_dir.resolve() / "evaluation/portal_pilot/experiment_summary.json", {"status": "completed"})
        return {"status": "completed", "experiment_id": "portal"}

    def toy(_root, _output, **kwargs):
        assert kwargs["backend"] is backend
        runner._write(args.output_dir.resolve() / "evaluation/kashmir_toy_scam/experiment_summary.json", {"status": "completed"})
        return {"status": "completed", "same_backend_object_passed": True}

    with mock.patch.object(runner, "bootstrap_repository", return_value=(root, runner.DEFAULT_REPO_REF)), \
            mock.patch.object(runner, "ensure_non_jax_dependencies", return_value={"before": {}, "after": {}}), \
            mock.patch.object(runner, "validate_tpu", return_value={"mesh_shape": {"replica": 2, "model": 4}, "packages": {"jax": "x", "jaxlib": "x"}}), \
            mock.patch.object(runner, "download_checkpoint", return_value={"passed": True}), \
            mock.patch.object(runner, "run_smoke_test", return_value={"status": "passed", "_backend": backend}), \
            mock.patch.object(runner, "run_evaluation", side_effect=portal) as portal_call, \
            mock.patch("evaluation.kashmir_toy_scam.run_toy_scam_evaluation", side_effect=toy) as toy_call:
        assert runner.run(args) == 0
    portal_call.assert_called_once()
    toy_call.assert_called_once()
    archive = args.output_dir.resolve().parent / (args.output_dir.name + ".zip")
    with zipfile.ZipFile(archive) as zf:
        names = zf.namelist()
        assert "qwen3_4b_evaluation_results/evaluation/portal_pilot/experiment_summary.json" in names
        assert "qwen3_4b_evaluation_results/evaluation/kashmir_toy_scam/experiment_summary.json" in names
        manifest = json.loads(zf.read("qwen3_4b_evaluation_results/run_manifest.json"))
        assert manifest["portal_pilot_status"] == "completed"
        assert manifest["kashmir_toy_scam_status"] == "completed"


def test_toy_failure_is_reported_and_preserves_portal_and_smoke_artifacts(tmp_path):
    args = _args(tmp_path)
    root = tmp_path / "repo"
    root.mkdir()
    backend = object()

    def portal(*_args, **_kwargs):
        runner._write(args.output_dir.resolve() / "evaluation/portal_pilot/experiment_summary.json", {"status": "completed"})
        return {"status": "completed"}

    with mock.patch.object(runner, "bootstrap_repository", return_value=(root, runner.DEFAULT_REPO_REF)), \
            mock.patch.object(runner, "ensure_non_jax_dependencies", return_value={"before": {}, "after": {}}), \
            mock.patch.object(runner, "validate_tpu", return_value={"mesh_shape": {"replica": 2, "model": 4}, "packages": {"jax": "x", "jaxlib": "x"}}), \
            mock.patch.object(runner, "download_checkpoint", return_value={}), \
            mock.patch.object(runner, "run_smoke_test", side_effect=lambda *_, **__: (runner._write(args.output_dir.resolve() / "smoke_test/smoke_test.json", {"status": "passed"}) or {"status": "passed", "_backend": backend})), \
            mock.patch.object(runner, "run_evaluation", side_effect=portal), \
            mock.patch("evaluation.kashmir_toy_scam.run_toy_scam_evaluation", side_effect=RuntimeError("toy integration failed")):
        assert runner.run(args) == 1
    archive = args.output_dir.resolve().parent / (args.output_dir.name + ".zip")
    with zipfile.ZipFile(archive) as zf:
        names = zf.namelist()
        assert "qwen3_4b_evaluation_results/smoke_test/smoke_test.json" in names
        assert "qwen3_4b_evaluation_results/evaluation/portal_pilot/experiment_summary.json" in names
        assert "qwen3_4b_evaluation_results/evaluation/kashmir_toy_scam/failure.json" in names
        manifest = json.loads(zf.read("qwen3_4b_evaluation_results/run_manifest.json"))
        assert manifest["portal_pilot_status"] == "completed"
        assert manifest["kashmir_toy_scam_status"] == "failed"
