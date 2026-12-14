# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""moe_expert_pool_rows: config field, CLI -> EngineArgs, compilation factors."""

import pytest
from pydantic import ValidationError

from vllm.config.offload import OffloadConfig
from vllm.engine.arg_utils import EngineArgs
from vllm.utils.argparse_utils import FlexibleArgumentParser


def test_default_is_off():
    assert OffloadConfig().moe_expert_pool_rows == 0


def test_compilation_factors_distinguish_the_pool_size():
    assert (
        OffloadConfig().compile_factors()
        != OffloadConfig(moe_expert_pool_rows=8).compile_factors()
    )


def test_negative_rows_are_rejected():
    with pytest.raises(ValidationError):
        OffloadConfig(moe_expert_pool_rows=-1)


def test_cli_flag_and_field():
    # Checks the CLI flag and the OffloadConfig field only. EngineArgs
    # construction and create_engine_config resolve a model (network or a
    # local snapshot), so they are out of scope here.
    parser = EngineArgs.add_cli_args(FlexibleArgumentParser())
    args = parser.parse_args(["--moe-expert-pool-rows", "16"])
    assert args.moe_expert_pool_rows == 16
    assert EngineArgs.moe_expert_pool_rows == 0
    assert (
        OffloadConfig(
            moe_expert_pool_rows=args.moe_expert_pool_rows
        ).moe_expert_pool_rows
        == 16
    )


def test_prefill_staging_is_on_by_default_and_can_be_disabled():
    parser = EngineArgs.add_cli_args(FlexibleArgumentParser())
    assert parser.parse_args([]).moe_expert_pool_prefill_staging
    args = parser.parse_args(["--no-moe-expert-pool-prefill-staging"])
    assert not args.moe_expert_pool_prefill_staging
    assert OffloadConfig().moe_expert_pool_prefill_staging


def test_native_expert_offload_cli_and_conflicts():
    parser = EngineArgs.add_cli_args(FlexibleArgumentParser())
    args = parser.parse_args(
        [
            "--moe-expert-pool-rows",
            "4",
            "--moe-expert-pool-backend",
            "native",
            "--moe-expert-pool-policy",
            "layer-frequency",
        ]
    )
    assert args.moe_expert_pool_backend == "native"
    assert args.moe_expert_pool_policy == "layer-frequency"
    with pytest.raises(ValidationError, match="whole-parameter"):
        OffloadConfig(moe_expert_pool_rows=4, uva={"cpu_offload_gb": 2})
    with pytest.raises(ValidationError, match="Calibrated"):
        OffloadConfig(
            moe_expert_pool_rows=4,
            moe_expert_pool_backend="native",
            moe_expert_pool_decode_plan="plan.json",
        )
