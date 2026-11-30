"""Waveform, rest schedule, nonuniform 1D diffusion mesh, and domain sizing."""

from __future__ import annotations

import torch


def _validate_rest_time_tensor(rest_time_s: torch.Tensor) -> torch.Tensor:
    if not bool(torch.isfinite(rest_time_s).all().detach().cpu().item()):
        raise ValueError("rest_time_s must be finite.")
    if bool((rest_time_s < 0.0).any().detach().cpu().item()):
        raise ValueError("rest_time_s must be non-negative.")
    return rest_time_s


def _resolve_rest_dt_tensor(
    default_rest_dt_s: torch.Tensor,
    *,
    device: torch.device,
    dtype: torch.dtype,
    batch_size: int,
) -> torch.Tensor:
    rest_dt = default_rest_dt_s.to(device=device, dtype=dtype)
    if rest_dt.shape != (batch_size,):
        raise ValueError(
            f"rest_dt_s must have shape [{batch_size}], got {tuple(rest_dt.shape)}."
        )
    if not bool(torch.isfinite(rest_dt).all().detach().cpu().item()):
        raise ValueError("rest_dt_s must be finite.")
    if bool((rest_dt <= 0.0).any().detach().cpu().item()):
        raise ValueError("rest_dt_s must be positive.")
    return rest_dt


def _rest_step_schedule(
    rest_time_s: torch.Tensor,
    dt: torch.Tensor,
    rest_dt_s: torch.Tensor,
) -> tuple[int, torch.Tensor]:
    """Shared rest-step count and per-case dt summing to ``rest_time_s``; ``rest_dt_s`` caps dt."""
    rest_dt = rest_dt_s.to(device=dt.device, dtype=dt.dtype)
    positive = rest_time_s > 0.0
    if not bool(positive.any().detach().cpu().item()):
        return 0, torch.zeros_like(dt)
    safe_dt = torch.clamp_min(rest_dt[positive], torch.finfo(dt.dtype).tiny)
    rest_steps = int(torch.ceil(torch.max(rest_time_s[positive] / safe_dt)).detach().cpu().item())
    rest_steps = max(rest_steps, 1)
    return rest_steps, rest_time_s / float(rest_steps)


def _build_triangular_waveform(
    start: torch.Tensor,
    vertex: torch.Tensor,
    scan_rate: torch.Tensor,
    *,
    cycles: int,
    points_per_segment: int,
    device: torch.device | str | None = None,
) -> dict[str, torch.Tensor]:
    """Vectorized triangular CV waveform for an already-packed batch."""
    if cycles < 1:
        raise ValueError("cycles must be >= 1.")
    if points_per_segment < 1:
        raise ValueError("points_per_segment must be >= 1.")
    if device is None:
        device = start.device
    batch_size = int(start.shape[0])
    n_segments = 2 * int(cycles)
    n_steps = int(points_per_segment) * n_segments
    segment_time = torch.abs(start - vertex) / scan_rate
    dt = segment_time / points_per_segment

    step_index = torch.arange(n_steps + 1, dtype=torch.long, device=device)
    segment = torch.clamp(step_index // points_per_segment, max=n_segments - 1)
    local = step_index - segment * points_per_segment
    frac = local.to(dtype=torch.float64) / float(points_per_segment)
    forward = segment.remainder(2) == 0
    voltage_profile = torch.where(
        forward,
        start[:, None] + (vertex - start)[:, None] * frac[None, :],
        vertex[:, None] + (start - vertex)[:, None] * frac[None, :],
    )
    times = step_index.to(dtype=torch.float64).view(1, n_steps + 1) * dt.view(
        batch_size, 1
    )
    return {"voltages": voltage_profile, "times": times, "dt": dt}


def _build_spatial_grid(
    interior_nodes: int,
    domain_length: float | torch.Tensor,
    *,
    growth_factor: float,
    device: torch.device | str | None = None,
) -> dict[str, torch.Tensor]:
    """1D finite-difference mesh (geometric if ``growth_factor > 1``) and stencil coefficients."""
    if interior_nodes <= 0:
        raise ValueError("grid_points must be positive.")
    if growth_factor < 1.0:
        raise ValueError("grid_growth_factor must be >= 1.0.")

    segment_count = interior_nodes + 1
    domain_length_t = torch.as_tensor(domain_length, dtype=torch.float64, device=device)
    if abs(growth_factor - 1.0) < 1.0e-12:
        spacing = domain_length_t[:, None].repeat(1, segment_count) / segment_count
    else:
        growth = torch.tensor(growth_factor, dtype=torch.float64, device=device)
        powers = torch.pow(growth, torch.arange(segment_count, dtype=torch.float64, device=device))
        base = domain_length_t * (growth - 1.0) / (torch.pow(growth, segment_count) - 1.0)
        spacing = base[:, None] * powers[None, :]
        spacing[:, -1] = domain_length_t - torch.sum(spacing[:, :-1], dim=1)

    edge_positions = torch.cat(
        (
            torch.zeros((spacing.shape[0], 1), dtype=torch.float64, device=device),
            torch.cumsum(spacing, dim=1),
        ),
        dim=1,
    )
    left_spacing = spacing[:, :-1]
    right_spacing = spacing[:, 1:]
    coeff_sum = left_spacing + right_spacing
    lower_coeff = 2.0 / (left_spacing * coeff_sum)
    diag_coeff = -2.0 / (left_spacing * right_spacing)
    upper_coeff = 2.0 / (right_spacing * coeff_sum)
    # One-sided dc/dx|_0 ≈ a0*c0 + a1*c1 + a2*c2 (second order), used to eliminate the surface
    # concentration c0; with one interior node it falls back to first order (a2 = 0).
    h0 = spacing[:, 0]
    if interior_nodes >= 2:
        h1 = spacing[:, 1]
        boundary_a0 = -(2.0 * h0 + h1) / (h0 * (h0 + h1))
        boundary_a1 = (h0 + h1) / (h0 * h1)
        boundary_a2 = -h0 / (h1 * (h0 + h1))
    else:
        boundary_a0 = -1.0 / h0
        boundary_a1 = 1.0 / h0
        boundary_a2 = torch.zeros_like(h0)
    return {
        "grid_x_m": edge_positions[:, 1:-1],
        "segment_spacing_m": spacing,
        "electrode_spacing_m": spacing[:, 0],
        "lower_coeff": lower_coeff,
        "diag_coeff": diag_coeff,
        "upper_coeff": upper_coeff,
        "boundary_a0": boundary_a0,
        "boundary_a1": boundary_a1,
        "boundary_a2": boundary_a2,
    }


def _resolve_domain_length(
    diffusion: torch.Tensor,
    total_time: torch.Tensor,
    domain_factor: float,
    *,
    active_mask: torch.Tensor,
) -> torch.Tensor:
    """Choose the diffusion-domain length for per-case meshes."""
    inactive_fill = torch.zeros_like(diffusion)
    active_diffusion = torch.where(active_mask, diffusion, inactive_fill)
    per_case_diffusion = torch.max(active_diffusion, dim=1).values
    per_case_diffusion = torch.where(
        per_case_diffusion > 0.0,
        per_case_diffusion,
        torch.full_like(per_case_diffusion, 1.0e-9),
    )
    return domain_factor * torch.sqrt(per_case_diffusion * total_time)
