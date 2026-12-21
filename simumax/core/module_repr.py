"""Representation helpers for SimuMax modules."""


def _addindent(text, num_spaces):
    lines = text.split("\n")
    if len(lines) == 1:
        return text
    first = lines.pop(0)
    lines = [(num_spaces * " ") + line for line in lines]
    return first + "\n" + "\n".join(lines)


def module_repr(module, *, show_full_name=False, show_details=True) -> str:
    extra_lines = []
    extra_repr = module.extra_repr()
    if extra_repr:
        extra_lines = extra_repr.split("\n")
    child_lines = []
    prev_mod_str = None
    prev_start_idx = 0
    for idx, child_module in enumerate(module.children_ordered_module):
        if show_full_name:
            mod_str = child_module.full_name + " " + repr(child_module)
        else:
            mod_str = repr(child_module)
        mod_str = _addindent(mod_str, 2)

        if prev_mod_str == mod_str:
            if child_lines:
                child_lines.pop()
            child_lines.append(
                "(" + str(prev_start_idx) + "->" + str(idx) + "): " + mod_str
            )
        else:
            child_lines.append("(" + str(idx) + "): " + mod_str)
            prev_start_idx = idx
        prev_mod_str = mod_str

    lines = extra_lines + child_lines
    main_str = module._get_name() + "("
    if lines:
        if len(extra_lines) == 1 and not child_lines:
            main_str += extra_lines[0]
        else:
            main_str += "\n  " + "\n  ".join(lines) + "\n"

    main_str += ")"

    if show_details:
        cost_info = module._cost_info
        main_str += f"\n\t1. cost: (total_time={cost_info.all_time:.2f} ms, fwd_details=(sum={cost_info.fwd_time+cost_info.fwd_net_time:.2f} ms, compute={cost_info.fwd_compute_time*1000:.2f} us, net={cost_info.fwd_net_time*1000:.2f} us), bwd_details=(sum={cost_info.bwd_time+cost_info.bwd_net_time:.2f} ms, compute={cost_info.bwd_compute_time*1000:.2f} us, net={cost_info.bwd_net_time*1000:.2f} us), flops={sum(module._compute_info.get_all_flops())/1e12:.2f} T) "

        module_info = module._model_info
        main_str += f"\n\t2. memory: (d_w={module_info.dense_weight_bytes}, d_g={module_info.dense_grad_bytes}, d_s={module_info.dense_state_bytes}, m_w={module_info.moe_weight_bytes}, m_g={module_info.moe_grad_bytes}, m_s={module_info.moe_state_bytes})"

    return main_str
