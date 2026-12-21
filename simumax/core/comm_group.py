"""MPI communication group compatibility helpers."""

try:
    from mpi4py import MPI
    enable_mpi = True
except ImportError:
    enable_mpi = False

from simumax.core.utils import get_rank_group


COM_BUFF = None


def get_comm_group(strategy):
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()
    rank_info = get_rank_group(rank, strategy)
    group_name = [
        "tp_group_id",
        "cp_group_id",
        "pp_group_id",
        "dp_group_id",
        "dp_cp_group_id",
        "ep_group_id",
        "edp_group_id",
    ]
    local_group_id = {k: rank_info[k] for k in group_name}
    local_group = {k: [] for k in group_name}
    for i in range(size):
        rank_info_i = get_rank_group(i, strategy)
        for name in group_name:
            if rank_info_i[name] == local_group_id[name]:
                local_group[name].append(i)
    group = comm.Get_group()
    return {
        k.split("_id")[0]: comm.Create(group.Incl(ranks))
        for k, ranks in local_group.items()
    }
