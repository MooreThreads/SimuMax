"""Runtime setup helpers for language-model modules."""

from __future__ import annotations

from typing import List

from simumax.core.model_struct import RecomputeStatus
from simumax.core.module_base import MetaModule


def _is_megatron_region_recompute_leaf(module):
    return bool(
        getattr(module, "enable_recompute", False)
        and (
            getattr(module, "megatron_checkpoint_body_leaf", False)
            or getattr(module, "megatron_discard_body_leaf", False)
        )
    )


def configure_llm_block_runtime(block, layer_idx):
    block.configure_runtime_prefill(
        prepare_status=True,
        call_stk_suffix=layer_idx,
    )
    return block


def configure_llm_model_runtime(model):
    model.configure_runtime_prefill(
        prepare_status=True,
        rank_scope=True,
    )
    return register_model_runtime_finalizer(model)


def prepare_model_recompute_status(model):
    model.pre_enable_recompute = False
    model.p_recom_m: MetaModule = None
    model.all_recompute_nodes: List[MetaModule] = []
    model.all_leaf_nodes: List[MetaModule] = []

    def add_ordered_module_hook(p_module: MetaModule, sub_module: MetaModule):
        cur_m = sub_module

        if cur_m.is_leaf_module:
            if model._is_recompute_transparent_leaf(cur_m):
                return
            cur_m.call_idx = len(model.all_leaf_nodes)
            model.all_leaf_nodes.append(cur_m)

            # set default recompute status
            if _is_megatron_region_recompute_leaf(cur_m):
                cur_m.recompute_status = RecomputeStatus.MIDDLE
                model.all_recompute_nodes.append(cur_m)

            if (
                cur_m.enable_recompute
                and getattr(cur_m, "megatron_discard_body_leaf", False)
            ):
                idx = int(getattr(cur_m, "megatron_discard_body_index", 0))
                size = int(getattr(cur_m, "megatron_discard_body_size", 1))
                if idx == 0:
                    cur_m.recompute_status = RecomputeStatus.FIRST
                elif idx == size - 1:
                    cur_m.recompute_status = RecomputeStatus.LAST
                else:
                    cur_m.recompute_status = RecomputeStatus.MIDDLE
                model.pre_enable_recompute = False
                model.p_recom_m = None
                return

            if (
                cur_m.enable_recompute
                and getattr(cur_m, "megatron_checkpoint_body_leaf", False)
            ):
                idx = int(getattr(cur_m, "megatron_checkpoint_body_index", 0))
                size = int(getattr(cur_m, "megatron_checkpoint_body_size", 1))
                if idx == 0:
                    cur_m.recompute_status = RecomputeStatus.FIRST
                elif idx == size - 1:
                    cur_m.recompute_status = RecomputeStatus.LAST
                else:
                    cur_m.recompute_status = RecomputeStatus.MIDDLE
                model.pre_enable_recompute = idx != size - 1
                model.p_recom_m = cur_m if model.pre_enable_recompute else None
                return

            cur_m.recompute_status = RecomputeStatus.NO_RECOMPUTE

    model.register_add_ordered_module_hooks(add_ordered_module_hook)


def register_model_runtime_finalizer(model):
    def finalize_model():
        prepare_model_recompute_status(model)
        model.set_leaf_full_name(model.full_name)
        model.status_ready = True

    model._post_init_finalizers.append(finalize_model)
    return model


__all__ = [
    "configure_llm_block_runtime",
    "configure_llm_model_runtime",
    "prepare_model_recompute_status",
    "register_model_runtime_finalizer",
]
