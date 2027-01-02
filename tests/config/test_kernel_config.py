# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for KernelConfig float32_matmul_precision and deprecated env fallback."""

import logging
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from pydantic import ValidationError

from vllm.config import KernelConfig, VllmConfig
from vllm.engine.arg_utils import EngineArgs
from vllm.utils.argparse_utils import FlexibleArgumentParser


def test_float32_matmul_precision_default_and_deprecated_env(
    monkeypatch: pytest.MonkeyPatch,
    caplog_vllm,
    disable_log_dedup,
):
    monkeypatch.delenv("VLLM_FLOAT32_MATMUL_PRECISION", raising=False)
    with caplog_vllm.at_level(logging.WARNING, logger="vllm"):
        cfg = VllmConfig()
    assert cfg.kernel_config.float32_matmul_precision == "highest"
    assert "VLLM_FLOAT32_MATMUL_PRECISION" not in caplog_vllm.text

    # Deprecated env var fallback (case-insensitive) emits warning and normalizes.
    caplog_vllm.clear()
    monkeypatch.setenv("VLLM_FLOAT32_MATMUL_PRECISION", "HIGH")
    with caplog_vllm.at_level(logging.WARNING, logger="vllm"):
        cfg_env = VllmConfig()
    assert cfg_env.kernel_config.float32_matmul_precision == "high"
    assert "VLLM_FLOAT32_MATMUL_PRECISION" in caplog_vllm.text
    assert "v0.38.0" in caplog_vllm.text
    assert "--float32-matmul-precision" in caplog_vllm.text

    # Explicit config value (even when equal to default "highest") takes
    # precedence over the deprecated env var without emitting a warning.
    caplog_vllm.clear()
    with caplog_vllm.at_level(logging.WARNING, logger="vllm"):
        cfg_explicit = VllmConfig(
            kernel_config=KernelConfig(float32_matmul_precision="highest")
        )
    assert cfg_explicit.kernel_config.float32_matmul_precision == "highest"
    assert "VLLM_FLOAT32_MATMUL_PRECISION" not in caplog_vllm.text


def test_float32_matmul_precision_validation_and_normalization():
    cfg = KernelConfig(float32_matmul_precision="MEDIUM")
    assert cfg.float32_matmul_precision == "medium"

    with pytest.raises(ValidationError):
        KernelConfig(float32_matmul_precision="invalid")

    # Post-construction assignment (as done by EngineArgs) is also validated.
    cfg_mutated = KernelConfig()
    cfg_mutated.float32_matmul_precision = "HIGH"  # type: ignore[assignment]
    assert cfg_mutated.resolve_float32_matmul_precision() == "high"

    cfg_bad = KernelConfig()
    cfg_bad.float32_matmul_precision = "bogus"  # type: ignore[assignment]
    with pytest.raises(ValueError, match="Invalid float32_matmul_precision"):
        cfg_bad.resolve_float32_matmul_precision()


def test_float32_matmul_precision_cli_and_mutual_exclusion(
    monkeypatch: pytest.MonkeyPatch,
    caplog_vllm,
    disable_log_dedup,
):
    parser = FlexibleArgumentParser()
    EngineArgs.add_cli_args(parser)

    # Case-insensitive CLI parsing.
    args = parser.parse_args(["--float32-matmul-precision", "MEDIUM"])
    engine_args = EngineArgs.from_cli_args(args)
    assert engine_args.create_kernel_config().float32_matmul_precision == "medium"

    # Explicit None keeps unset default (falls back to env/default in VllmConfig).
    args_none = parser.parse_args(["--float32-matmul-precision", "None"])
    assert EngineArgs.from_cli_args(args_none).float32_matmul_precision is None

    # Invalid choice rejected by argparse.
    with pytest.raises(SystemExit):
        parser.parse_args(["--float32-matmul-precision", "invalid"])

    # CLI flag overrides deprecated env var without warning.
    monkeypatch.setenv("VLLM_FLOAT32_MATMUL_PRECISION", "high")
    args_override = parser.parse_args(["--float32-matmul-precision", "highest"])
    engine_args_override = EngineArgs.from_cli_args(args_override)
    assert engine_args_override.float32_matmul_precision == "highest"
    assert engine_args_override.kernel_config.float32_matmul_precision is None
    with caplog_vllm.at_level(logging.WARNING, logger="vllm"):
        cfg = VllmConfig(kernel_config=engine_args_override.create_kernel_config())
    assert cfg.kernel_config.float32_matmul_precision == "highest"
    assert "VLLM_FLOAT32_MATMUL_PRECISION" not in caplog_vllm.text

    # Specifying both --float32-matmul-precision and kernel_config field fails.
    args_conflict = parser.parse_args(
        [
            "--float32-matmul-precision",
            "high",
            "--kernel-config",
            '{"float32_matmul_precision": "medium"}',
        ]
    )
    engine_args_conflict = EngineArgs.from_cli_args(args_conflict)
    with pytest.raises(ValueError, match="mutually exclusive"):
        engine_args_conflict.create_kernel_config()


def test_float32_matmul_precision_compile_factors_parity(
    monkeypatch: pytest.MonkeyPatch,
    disable_log_dedup,
):
    monkeypatch.delenv("VLLM_FLOAT32_MATMUL_PRECISION", raising=False)
    cfg_highest = VllmConfig(
        kernel_config=KernelConfig(float32_matmul_precision="highest")
    )
    cfg_high_explicit = VllmConfig(
        kernel_config=KernelConfig(float32_matmul_precision="high")
    )
    assert cfg_highest.compile_factors() != cfg_high_explicit.compile_factors()

    monkeypatch.setenv("VLLM_FLOAT32_MATMUL_PRECISION", "high")
    cfg_high_env = VllmConfig()
    assert cfg_high_env.compile_factors() == cfg_high_explicit.compile_factors()


def test_gpu_worker_sets_float32_matmul_precision_from_kernel_config(
    monkeypatch: pytest.MonkeyPatch,
    disable_log_dedup,
):
    from vllm.v1.worker.gpu_worker import Worker
    from vllm.v1.worker.worker_base import WorkerBase

    monkeypatch.setenv("VLLM_FLOAT32_MATMUL_PRECISION", "medium")
    vllm_config = VllmConfig(
        kernel_config=KernelConfig(float32_matmul_precision="high")
    )

    def fake_base_init(self, vllm_config, **_kwargs):
        self.vllm_config = vllm_config
        self.parallel_config = SimpleNamespace(enable_fault_tolerance=False)

    with (
        patch.object(Worker, "_validate_triton", return_value=None),
        patch.object(Worker, "_make_elastic_ep_executor", return_value=None),
        patch.object(Worker, "_validate_profiler_config", return_value=None),
        patch.object(WorkerBase, "__init__", fake_base_init),
        patch(
            "vllm.v1.worker.gpu_worker.torch.set_float32_matmul_precision"
        ) as mock_set,
    ):
        Worker(
            vllm_config=vllm_config,
            local_rank=0,
            rank=0,
            distributed_init_method="tcp://127.0.0.1:12345",
        )

    mock_set.assert_called_once_with("high")
