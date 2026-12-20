"""Conservative reaction reachability for internal CPU/CUDA simulation tables."""

from __future__ import annotations

from typing import Mapping

import torch

from .mechanism import EDGE_ROLE_CODES, KINETICS_CODES


def reachable_events(
    bulk: torch.Tensor,
    tables: Mapping[str, torch.Tensor],
    event_rate_law: torch.Tensor,
) -> torch.Tensor:
    """Keep events that can ever act, starting from the uniform bulk state.

    This is a structural closure, not a rate/current tolerance. In particular,
    products absent initially can enable later reactions, and arbitrarily small
    nonzero seeds count. Enabled events conservatively expose *all* participants.
    Only internal event lists are filtered; species slots and caller data stay
    intact. The closure runs on the simulation device, including CUDA.

    Non-elementary mass action uses a concentration floor in the native solver.
    Treat those nonzero-rate directions as possible even at zero concentration,
    preserving that existing behavior rather than imposing polynomial kinetics.
    """
    event_case = tables["event_case"]
    count = event_case.numel()
    device = bulk.device
    if count == 0:
        return torch.empty(0, dtype=torch.bool, device=device)

    edge_event = tables["edge_event"]
    edge_state = tables["edge_state"]
    edge_order = tables["edge_order"]
    side = (tables["edge_role"] == EDGE_ROLE_CODES["product"]).long()
    direction = 2 * edge_event + side
    participant = event_case[edge_event] * bulk.shape[1] + edge_state
    is_ma = event_rate_law == KINETICS_CODES["mass_action"]
    is_bv = event_rate_law == KINETICS_CODES["butler_volmer"]
    rows = tables["event_param_row"]
    rates = bulk.new_zeros((count, 2))
    rates[is_ma] = tables["mass_action_params"][rows[is_ma]]
    rates[is_bv] = tables["bv_params"][rows[is_bv], 2, None]

    # Pruning must not hide invalid inputs from the native numerical checks.
    # Keep such events conservatively, including their downstream participants.
    uncertain = torch.zeros(count, dtype=torch.bool, device=device)
    uncertain[is_ma] = ~torch.isfinite(tables["mass_action_params"][rows[is_ma]]).all(dim=1)
    uncertain[is_bv] = ~torch.isfinite(tables["bv_params"][rows[is_bv]]).all(dim=1)
    invalid_edge = ~(torch.isfinite(edge_order) & torch.isfinite(tables["edge_stoich"]))
    invalid_event = torch.zeros(count, dtype=torch.long, device=device)
    invalid_event.scatter_add_(0, edge_event, invalid_edge.long())
    uncertain |= (invalid_event != 0) | ~torch.isfinite(bulk).all(dim=1)[event_case]

    # Match the native elementary-side rule: each order is 0/1/2, total <= 2.
    invalid_order = ~((edge_order == 0) | (edge_order == 1) | (edge_order == 2))
    invalid = torch.zeros(2 * count, dtype=torch.long, device=device)
    invalid.scatter_add_(0, direction, invalid_order.long())
    total_order = bulk.new_zeros(2 * count)
    total_order.scatter_add_(0, direction, edge_order)
    floored = is_ma[:, None] & ((invalid.view(-1, 2) != 0) | (total_order.view(-1, 2) > 2))
    # BV always depends on its endpoint concentration, regardless of edge order.
    required = (edge_order > 0) | is_bv[edge_event]
    reachable = (bulk != 0).flatten()

    def enabled_events() -> torch.Tensor:
        missing = torch.zeros(2 * count, dtype=torch.long, device=device)
        missing.scatter_add_(0, direction, (required & ~reachable[participant]).long())
        return uncertain | ((rates != 0) & (floored | (missing.view(-1, 2) == 0))).any(dim=1)

    # Each nonterminal round discovers at least one species in a case; S rounds
    # therefore cover chains in every lane without a GPU->CPU convergence sync.
    for _ in range(bulk.shape[1]):
        enabled = enabled_events()
        discovered = torch.zeros_like(reachable, dtype=torch.long)
        discovered.scatter_add_(0, participant, enabled[edge_event].long())
        reachable = reachable | (discovered != 0)
    return enabled_events()
