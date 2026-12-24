"""instantgr: global routing with InstantGR 2.0's flow (docs/instantgr.md): d.global_route(engine='instantgr').

flow: the flow and global_route; dag: the routing DAG and its layer DP in torch; kernels: that DP as Triton kernels;
flt: flexible layer transitions; cost: the ISPD 2024 cost (cost='ispd24')."""
from .flow import global_route

__all__ = ['global_route']
