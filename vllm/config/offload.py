# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Configuration for model weight offloading."""

import warnings
from typing import Literal

from pydantic import Field, model_validator

from vllm.config.utils import CompileFactors, config, get_compile_factors

OffloadBackend = Literal["auto", "uva", "prefetch"]


@config
class UVAOffloadConfig:
    """Configuration for UVA (Unified Virtual Addressing) CPU offloading.

    Uses zero-copy access from CPU-pinned memory. Simple but requires
    fast CPU-GPU interconnect.
    """

    cpu_offload_gb: float = Field(default=0, ge=0)
    """The space in GiB to offload to CPU, per GPU. Default is 0, which means
    no offloading. Intuitively, this argument can be seen as a virtual way to
    increase the GPU memory size. For example, if you have one 24 GB GPU and
    set this to 10, virtually you can think of it as a 34 GB GPU. Then you can
    load a 13B model with BF16 weight, which requires at least 26GB GPU memory.
    Note that this requires fast CPU-GPU interconnect, as part of the model is
    loaded from CPU memory to GPU memory on the fly in each model forward pass.
    This uses UVA (Unified Virtual Addressing) for zero-copy access.
    """

    cpu_offload_params: set[str] = Field(default_factory=set)
    """The set of parameter name segments to target for CPU offloading.
    Unmatched parameters are not offloaded. If this set is empty, parameters
    are offloaded non-selectively until the memory limit defined by
    `cpu_offload_gb` is reached.
    Examples:
        - For parameter name "mlp.experts.w2_weight":
            - "experts" or "experts.w2_weight" will match.
            - "expert" or "w2" will NOT match (must be exact segments).
    This allows distinguishing parameters like "w2_weight" and "w2_weight_scale".
    """


@config
class PrefetchOffloadConfig:
    """Configuration for prefetch-based CPU offloading.

    Groups layers and uses async H2D prefetch to hide transfer latency.
    """

    offload_group_size: int = Field(default=0, ge=0)
    """Group every N layers together. Offload last `offload_num_in_group`
    layers of each group. Default is 0 (disabled).
    Example: group_size=8, num_in_group=2 offloads layers 6,7,14,15,22,23,...
    Unlike cpu_offload_gb, this uses explicit async prefetching to hide transfer
    latency.
    """

    offload_num_in_group: int = Field(default=1, ge=1)
    """Number of layers to offload per group.
    Must be <= offload_group_size. Default is 1."""

    offload_prefetch_step: int = Field(default=1, ge=0)
    """Number of layers to prefetch ahead.
    Higher values hide more latency but use more GPU memory. Default is 1."""

    offload_params: set[str] = Field(default_factory=set)
    """The set of parameter name segments to target for prefetch offloading.
    Unmatched parameters are not offloaded. If this set is empty, ALL
    parameters of each offloaded layer are offloaded.
    Uses segment matching: "w13_weight" matches "mlp.experts.w13_weight"
    but not "mlp.experts.w13_weight_scale".
    """


@config
class OffloadConfig:
    """Configuration for model weight offloading to reduce GPU memory usage."""

    offload_backend: OffloadBackend = "auto"
    """The backend for weight offloading. Options:
    - "auto": Selects based on which sub-config has non-default values
      (prefetch if offload_group_size > 0, uva if cpu_offload_gb > 0).
    - "uva": UVA (Unified Virtual Addressing) zero-copy offloading.
    - "prefetch": Async prefetch with group-based layer offloading.
    """

    uva: UVAOffloadConfig = Field(default_factory=UVAOffloadConfig)
    """Parameters for UVA offloading backend."""

    prefetch: PrefetchOffloadConfig = Field(default_factory=PrefetchOffloadConfig)
    """Parameters for prefetch offloading backend."""

    moe_expert_pool_rows: int = Field(default=0, ge=0)
    """Resident expert rows per layer. Zero disables expert offloading."""

    moe_expert_pool_backend: Literal["auto", "native"] = "auto"
    """Use the shared Marlin pool when compatible, or stage the native
    backend's expert projections in reusable layer windows. Native layout
    always uses layer-local replacement, including for global-lru."""

    moe_expert_pool_transfer: Literal["stock", "balanced", "pipelined"] = "stock"
    """Sparse row transfer implementation. Pipelined Marlin decode overlaps
    down-projection staging with gate/up computation on the same miss list."""

    moe_expert_pool_prefill_layout: Literal[
        "partition", "dense-dma", "selective", "selective-sync", "calibrated"
    ] = "partition"
    """Staged wide batches use two expert partitions or one packed Marlin window."""

    moe_expert_pool_prefill_min_tokens: int = Field(default=512, ge=0)
    """Prefill staging threshold in tokens. Zero uses the router geometry."""

    moe_expert_pool_prefill_plan: str | None = None
    """Device- and layout-matched prefill plan from the development benchmark."""

    moe_expert_pool_profile: str | None = None
    """Optional per-layer placement under the configured row budget."""

    moe_expert_pool_policy: Literal["global-lru", "layer-lru", "layer-frequency"] = (
        "global-lru"
    )
    """Decode placement policy. Layer-local policies keep fixed per-layer capacity."""

    moe_expert_pool_decode_plan: str | None = None
    """Optional measured crossover between wide planned and direct expert reads."""

    moe_expert_pool_fused_route_check: bool = False
    """Fuse the existing small-batch route validity reduction on the GPU."""

    moe_expert_pool_max_decode_lanes: Literal[64, 128, 256, 512, 1024, 2048] = 64
    """Maximum router lanes served by the GPU planner (tokens times top-k).
    Above 512, the 128-expert, top-8 layer-frequency path can admit misses
    even within the read-only staging range."""

    moe_expert_pool_prefill_staging: bool = True
    """With the expert pool, large prefill steps copy each full layer into a
    device buffer, prefetched one layer ahead without host synchronization.
    Non-resident experts are read from this buffer instead of host memory.
    Costs two layers' worth of expert weights in GPU memory and copies
    resident rows too, avoiding a readback of the device-managed placement."""

    @model_validator(mode="after")
    def validate_offload_config(self) -> "OffloadConfig":
        """Validate offload configuration constraints."""
        if self.offload_backend == "prefetch" or self.prefetch.offload_group_size > 0:
            if self.prefetch.offload_num_in_group > self.prefetch.offload_group_size:
                raise ValueError(
                    f"offload_num_in_group ({self.prefetch.offload_num_in_group})"
                    f" must be <= offload_group_size"
                    f" ({self.prefetch.offload_group_size})"
                )
            if self.prefetch.offload_prefetch_step < 1:
                raise ValueError(
                    f"offload_prefetch_step"
                    f" ({self.prefetch.offload_prefetch_step})"
                    f" must be >= 1 when prefetch offloading is enabled"
                    f" (offload_group_size > 0)"
                )

        # Warn if both backends have non-default values
        uva_active = self.uva.cpu_offload_gb > 0
        prefetch_active = self.prefetch.offload_group_size > 0
        if self.moe_expert_pool_rows:
            if (
                self.moe_expert_pool_transfer == "pipelined"
                or self.moe_expert_pool_max_decode_lanes > 512
            ) and (
                self.moe_expert_pool_backend == "native"
                or self.moe_expert_pool_policy != "layer-frequency"
            ):
                raise ValueError(
                    "Pipelined decode and wide admission require the "
                    "layer-frequency Marlin pool"
                )
            if uva_active or prefetch_active:
                raise ValueError(
                    "Choose either expert offload or whole-parameter offload"
                )
            if self.moe_expert_pool_backend == "native" and (
                self.moe_expert_pool_profile
                or self.moe_expert_pool_prefill_plan
                or self.moe_expert_pool_decode_plan
            ):
                raise ValueError("Calibrated plans require the Marlin expert pool")
            if (
                self.moe_expert_pool_prefill_layout == "calibrated"
                and not self.moe_expert_pool_prefill_plan
            ):
                raise ValueError("Calibrated prefill requires a prefill plan")
        if self.offload_backend == "uva" and prefetch_active:
            warnings.warn(
                "Prefetch offload fields are set but offload_backend='uva'. "
                "Prefetch settings will be ignored.",
                stacklevel=2,
            )
        elif self.offload_backend == "prefetch" and uva_active:
            warnings.warn(
                "UVA offload fields are set but offload_backend='prefetch'. "
                "UVA settings will be ignored.",
                stacklevel=2,
            )
        elif self.offload_backend == "auto" and uva_active and prefetch_active:
            warnings.warn(
                "Both UVA and prefetch offload fields are set with "
                "offload_backend='auto'. Prefetch backend will be selected. "
                "Set offload_backend explicitly to suppress this warning.",
                stacklevel=2,
            )
        return self

    def compile_factors(self) -> CompileFactors:
        """Provide a hash that uniquely identifies all the offload configs.

        All fields are included because PrefetchOffloader patches module
        forwards and inserts custom ops (wait_prefetch, start_prefetch)
        into the computation graph. Changing any offload setting can
        alter which layers are hooked and how prefetch indices are
        computed, so the compilation cache must distinguish them.
        """
        return get_compile_factors(self, ignored_factors=set())
