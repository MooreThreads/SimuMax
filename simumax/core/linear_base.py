"""Linear-style primitive module bases."""

from simumax.core.module_base import MetaModule
from simumax.core.tensor import TensorSize
from simumax.core.native_linear_memory import init_weight_identity, transient_dummy_wgrad_bytes


class LinearBase(MetaModule):
    def __init__(self, input_size, output_size, strategy, system, specific_name='', parent_module=None):
        super().__init__(strategy, system, specific_name, parent_module)
        self.input_size = input_size
        self.output_size = output_size
        # Set by the owning module using semantic roles (e.g. expert_fc1).
        self.wgrad_delay_module_name = None
        init_weight_identity(self)

    @property
    def micro_input_tensor(self) -> TensorSize:
        return TensorSize(shape=[])

    def get_weight(self):
        return TensorSize(shape=(self.output_size, self.input_size), dtype='fp8' if self.strategy.fp8 else 'bf16')

    def _native_dummy_wgrad_peak_bytes(self):
        return transient_dummy_wgrad_bytes(self)

    def _record_te_dummy_wgrad_shape(self, output_size=None, input_size=None, grouped_linear=False):
        version_enabled = (
            self.strategy.te_grouped_linear_dummy_wgrad_memory_enabled
            if grouped_linear
            else self.strategy.te_dummy_wgrad_memory_enabled
        )
        if not (
            self.strategy.use_fused_grad_accumulation
            and version_enabled
        ):
            return
        output_size = self.output_size if output_size is None else output_size
        input_size = self.input_size if input_size is None else input_size
        # TE caches dummy tensors by (rows, cols, dtype). The dtype is the parameter dtype,
        # not the main_grad accumulation dtype.
        elem_size = self.dtype_to_element_size.get(self.strategy.dtype, self.dtype_to_element_size["bf16"])
        self._model_info.te_dummy_wgrad_shapes.add((int(output_size), int(input_size), int(elem_size)))

    def get_gemm_mnk(self, stage, format=False):
        """Get the m, n, k of the gemm operation, include forward and backward(bwd_act, bwd_w) pass"""
        inp_tensor = self.micro_input_tensor
        if inp_tensor.ndim == 2:
            bs = inp_tensor.shape[0]
        else:
            bs = inp_tensor.shape[0] * inp_tensor.shape[1]
        print(self.input_info.tensors[0])
        inp = self.input_size
        out = self.output_size
        if stage == 'fwd':
            return [[bs, inp], [inp, out], [bs, out]] if format else bs, inp, out
        elif stage == 'bwd_act':
            return [[bs, out], [out, inp], [bs, inp]] if format else bs, out, inp
        elif stage == 'bwd_w':
            return [[out, bs], [bs, inp], [out, inp]] if format else out, bs, inp
        elif stage == 'all':
            # get ms, ns, ks for all stages, fwd, bwd_act, bwd_w
            return [bs, bs, out], [inp, out, bs], [out, inp, inp]

    def get_gemm_bmnk(self, stage, format=False):
        """Get the b, m, k, n of the gemm operation, include forward and backward(bwd_grad_act, bwd_grad_w) pass sequently"""
        inp_tensor = self.micro_input_tensor
        if inp_tensor.ndim == 2:
            bs, seq_len = 1, inp_tensor.shape[0]
        else:
            bs, seq_len = inp_tensor.shape[:2]
        inp = self.input_size
        out = self.output_size
        bs, seq_len, inp, out = int(bs), int(seq_len), int(inp), int(out)
        if stage == 'fwd':
            return [[bs, seq_len, inp], [inp, out], [bs, out]] if format else dict(B=bs, M=seq_len, K=inp, N=out, layout='TN', accumulate=False, out_dtype='bf16')
        elif stage == 'bwd_grad_act':
            return [[bs, seq_len, out], [out, inp], [bs, inp]] if format else dict(B=bs, M=seq_len, K=out, N=inp, layout='NN', accumulate=False, out_dtype='bf16')
        elif stage == 'bwd_grad_w':
            return [[1, out, bs*seq_len], [bs*seq_len, inp], [out, inp]] if format else dict(B=1, M=out, K=bs*seq_len, N=inp, layout='NT', accumulate=True, out_dtype='bf16' if self.strategy.grad_reduce_in_bf16 else 'fp32')
        elif stage == 'all':
            # get bs, ms,  ks, ns for all stages, fwd, bwd_grad_act, bwd_grad_w, sequently
            return dict(B=[bs, bs, 1], M=[seq_len, seq_len, out], K=[inp, out, bs*seq_len], N=[out, inp, inp], layout=['TN', 'NN', 'NT'], accumulate=[False, False, True], out_dtype=['bf16', 'bf16', 'bf16' if self.strategy.grad_reduce_in_bf16 else 'fp32'])

    def get_input_shapes_desc(self, stage):
        bmnk_info = self.get_gemm_bmnk(stage)
        b, m, n, k = bmnk_info['B'], bmnk_info['M'], bmnk_info['N'], bmnk_info['K']
        layout = bmnk_info['layout']
        accumulate = bmnk_info['accumulate']
        out_dtype = bmnk_info['out_dtype']
        return f'b={b}, m={m}, k={k}, n={n}, layout={layout}, accumulate={accumulate}, out_dtype={out_dtype}'

    def parse_fwd_bwd_gemm_shape(self):
        x = self.input_info
        if x.tensors[0].ndim == 3:
            batch_size = int(x.tensors[0].shape[0] * x.tensors[0].shape[1])
        elif x.tensors[0].ndim == 2:
            batch_size = int(x.tensors[0].shape[0])
        else:
            raise NotImplementedError("Only support 2D and 3D tensors")

        fwd_lhs_shape, fwd_rhs_shape, fwd_out_shape = self.get_gemm_mnk('fwd', format=True)
        bwd_a_lhs_shape, bwd_a_rhs_shape, bwd_a_out_shape = self.get_gemm_mnk('bwd', format=True)
        bwd_w_lhs_shape, bwd_w_rhs_shape, bwd_w_out_shape = self.get_gemm_mnk('bwd_w', format=True)

        return {
            "fwd_lhs_shape": fwd_lhs_shape,
            "fwd_rhs_shape": fwd_rhs_shape,
            "fwd_out_shape": fwd_out_shape,
            "bwd_a_lhs_shape": bwd_a_lhs_shape,
            "bwd_a_rhs_shape": bwd_a_rhs_shape,
            "bwd_a_out_shape": bwd_a_out_shape,
            "bwd_w_lhs_shape": bwd_w_lhs_shape,
            "bwd_w_rhs_shape": bwd_w_rhs_shape,
            "bwd_w_out_shape": bwd_w_out_shape
        }


class GroupLinearBase(LinearBase):
    """Base class for GroupGemm"""
    def __init__(self, local_expert_num, input_size: int, output_size: int, strategy, system, specific_name='', parent_module=None) -> None:
        super().__init__(input_size, output_size, strategy, system, specific_name, parent_module)
        self.local_expert_num = local_expert_num
        self.enable_forward_runtime()
        self.configure_runtime_leaf_atom(name="Linear")

    def get_input_shapes_desc(self, stage):
        assert self.input_info.tensors[0].size(0) % self.local_expert_num == 0, f'input size {self.input_info.tensors[0].size(0)} is not divisible by local_expert_num {self.local_expert_num} {self.strategy.parallelism}'
        num_tokens = self.input_info.tensors[0].size(0) // self.local_expert_num
        shape_str = f'ng={self.local_expert_num}, M={num_tokens}, N={self.output_size}, K={self.input_size}'

        dtype_str = f", dtype={'fp8' if self.strategy.fp8 else 'bf16'}, out_dtype=bf16, main_grad_dtype={'bf16' if self.strategy.grad_reduce_in_bf16 else 'fp32'}"
        # if self.strategy.fp8:
        shape_str += dtype_str
        if stage == 'fwd':
            shape_str += ', stage=fwd, grad=False, accumulate=False, use_split_accumulator=False, single_output=True'
        elif stage == 'bwd_grad_act':
            shape_str += ', stage=bwd_grad_act, grad=True, accumulate=False, use_split_accumulator=True, single_output=False'
        elif stage == 'bwd_grad_w':
            shape_str += ', stage=bwd_grad_w, grad=True, accumulate=True, use_split_accumulator=True, single_output=False'
        else:
            raise ValueError(f'Invalid stage: {stage}')
        return shape_str
