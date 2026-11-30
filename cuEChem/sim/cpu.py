"""Native CPU CV runner: fixed batch chunks solved in spawned single-thread processes."""

from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from contextlib import contextmanager
from dataclasses import dataclass
import multiprocessing
import os
from typing import Any, Sequence

import torch

from .batch import CVGraphBatchBuilder, CVGraphSparseBatch
from .chem_step_bef_CV import ChemicalPreparationCache, _prepare_chemical_wait
from .constants import (
    DEFAULT_CN_RETRY_DEPTH,
    DEFAULT_STARTUP_RAMPS,
    DEFAULT_STARTUP_GRADING_DEPTH,
)
from .driver import _require_uniform_schedule, simulate_cv_sparse
from .mechanism import CVGraphCase
from .resolution import ResolutionPolicy
from .simulate import (
    _apply_resolution_policy,
    _combine_sparse_waveform_group_results,
    _domain_length_from_sparse_batch,
    _expand_scan_rate_panel,
    _validate_scan_rate_panel,
    _scalar_result_count,
    _slice_case_override,
    _validate_config_fields,
    _validate_native_result,
)


_WORKER_THREAD_ENV = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


@dataclass(frozen=True)
class CpuCVProcessConfig:
    """Numerical and process controls for :func:`simulate_cv_graph_batch_processes`."""

    grid_points: int = 96
    domain_factor: float = 8.0
    grid_growth_factor: float = 1.03
    time_substeps: int = 1
    chunk_size: int = 8
    max_workers: int = 1
    max_pending_futures: int | None = None
    resolution_policy: ResolutionPolicy | None = None
    startup_ramps: int = DEFAULT_STARTUP_RAMPS
    startup_grading_depth: int = DEFAULT_STARTUP_GRADING_DEPTH
    cn_retry_depth: int = DEFAULT_CN_RETRY_DEPTH
    return_surface_concentration: bool = False

    def __post_init__(self) -> None:
        _validate_config_fields(
            self,
            ("grid_points", "time_substeps", "chunk_size", "max_workers"),
            "max_pending_futures",
        )


def _initialize_cpu_process_worker() -> None:
    """Pin each spawned worker to one Torch thread (BLAS/OpenMP variables are set before spawn)."""

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if torch.get_num_threads() != 1 or torch.get_num_interop_threads() != 1:
        raise RuntimeError("Native CPU CV workers require exactly one Torch thread.")


@contextmanager
def _single_thread_spawn_environment():
    """Make worker thread limits visible before spawned interpreters import Torch."""

    previous = {name: os.environ.get(name) for name in _WORKER_THREAD_ENV}
    for name in _WORKER_THREAD_ENV:
        os.environ[name] = "1"
    try:
        yield
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _validate_native_cpu_result(result: dict[str, Any]) -> None:
    _validate_native_result(
        result,
        backend="native_cpu_full",
        label="Process-sharded CPU CV",
        error=RuntimeError,
    )


def _run_native_cpu_chunk(
    sparse_batch: CVGraphSparseBatch,
    domain_length_override: torch.Tensor,
    config: CpuCVProcessConfig,
) -> dict[str, Any]:
    result = simulate_cv_sparse(
        sparse_batch,
        grid_points=config.grid_points,
        domain_factor=config.domain_factor,
        grid_growth_factor=config.grid_growth_factor,
        time_substeps=config.time_substeps,
        startup_ramps=config.startup_ramps,
        startup_grading_depth=config.startup_grading_depth,
        cn_retry_depth=config.cn_retry_depth,
        return_surface_concentration=config.return_surface_concentration,
        device="cpu",
        domain_length_override=domain_length_override,
    )
    _validate_native_cpu_result(result)
    # The parent holds the full batch; do not send the chunk batch back over IPC.
    result.pop("sparse_reaction_batch", None)
    return result


def _contiguous_chunks(batch_size: int, chunk_size: int) -> tuple[tuple[int, ...], ...]:
    return tuple(
        tuple(range(start, min(start + chunk_size, batch_size)))
        for start in range(0, batch_size, chunk_size)
    )


def _run_bounded_process_chunks(
    jobs: Sequence[
        tuple[CVGraphSparseBatch, torch.Tensor, CpuCVProcessConfig]
    ],
    *,
    max_workers: int,
    max_pending_futures: int,
) -> list[dict[str, Any]]:
    """Run jobs with a hard bound on submitted, incomplete futures."""

    results: list[dict[str, Any] | None] = [None] * len(jobs)
    next_job = 0
    pending: dict[Future[dict[str, Any]], int] = {}
    context = multiprocessing.get_context("spawn")

    with _single_thread_spawn_environment():
        with ProcessPoolExecutor(
            max_workers=max_workers,
            mp_context=context,
            initializer=_initialize_cpu_process_worker,
        ) as executor:
            while next_job < len(jobs) and len(pending) < max_pending_futures:
                pending[
                    executor.submit(_run_native_cpu_chunk, *jobs[next_job])
                ] = next_job
                next_job += 1

            try:
                while pending:
                    done, _ = wait(tuple(pending), return_when=FIRST_COMPLETED)
                    for future in done:
                        job_index = pending.pop(future)
                        results[job_index] = future.result()
                    while next_job < len(jobs) and len(pending) < max_pending_futures:
                        pending[
                            executor.submit(_run_native_cpu_chunk, *jobs[next_job])
                        ] = next_job
                        next_job += 1
            except BaseException:
                for future in pending:
                    future.cancel()
                raise

    if any(result is None for result in results):
        raise RuntimeError("Process-sharded CPU CV did not return every fixed chunk.")
    return [result for result in results if result is not None]


def _effective_pending_future_limit(
    *,
    job_count: int,
    max_workers: int,
    configured_limit: int | None,
) -> int:
    """Keep enough work in flight to occupy workers without queuing excess IPC."""

    requested_limit = configured_limit or max_workers
    return min(job_count, requested_limit)


def simulate_cv_graph_batch_processes(
    cases: Sequence[CVGraphCase],
    *,
    config: CpuCVProcessConfig | None = None,
    waiting_time_s: float = 0.0,
    scan_rates_v_per_s: Sequence[float] | None = None,
    chemical_cache: ChemicalPreparationCache | None = None,
) -> dict[str, Any]:
    """Solve graph CV cases on the native CPU solver as fixed chunks in spawned processes.

    Set ``config.return_surface_concentration=True`` to include the electrode-surface
    concentration in mol/m³ at every scan sample, with shape [cases, samples, species].

    ``max_workers`` changes scheduling; ``chunk_size`` sets the native batch size.
    Newton acceptance is per case. The result has the keys of
    :func:`~cuEChem.sim.simulate_cv_graph_batch`.
    ``waiting_time_s`` evolves bulk chemistry before planning and process sharding.
    With ``scan_rates_v_per_s``, chemical waiting runs once per input case, then each
    prepared case runs at every supplied rate before resolution planning and chunking.
    Flat output row ``case_index * len(scan_rates_v_per_s) + rate_index`` follows the
    supplied rate order. Other experiment fields, including electrode rest, are preserved.
    With ``None``, each case uses its own scan rate. Input cases are never modified.
    ``chemical_cache`` reuses pre-CV chemical concentrations in the parent process,
    before rate expansion and worker sharding.
    """

    if config is None:
        config = CpuCVProcessConfig()
    if not isinstance(config, CpuCVProcessConfig):
        raise TypeError("config must be a CpuCVProcessConfig instance.")

    rates = _validate_scan_rate_panel(scan_rates_v_per_s)
    cases = _prepare_chemical_wait(cases, waiting_time_s, device="cpu", cache=chemical_cache)
    cases = _expand_scan_rate_panel(cases, rates)
    cases, config, plan = _apply_resolution_policy(cases, config)

    from .native import cpu_backend_available

    if not cpu_backend_available():
        raise RuntimeError("Process-sharded CPU CV requires the native CPU extension.")

    sparse_batch = CVGraphBatchBuilder().build(
        cases
    ).to_sparse_reaction_batch()
    _require_uniform_schedule(sparse_batch, "Process-sharded CPU CV")

    # Domain lengths come from the full batch, so they do not depend on the chunking.
    full_domain_length = _domain_length_from_sparse_batch(
        sparse_batch,
        domain_factor=config.domain_factor,
        device=torch.device("cpu"),
    )
    batch_size = int(sparse_batch.num_cases)
    chunk_indices = _contiguous_chunks(batch_size, config.chunk_size)
    jobs: list[
        tuple[CVGraphSparseBatch, torch.Tensor, CpuCVProcessConfig]
    ] = []
    for indices in chunk_indices:
        sub_batch = sparse_batch.select_cases(indices)
        sub_domain = _slice_case_override(full_domain_length, indices)
        jobs.append((sub_batch, sub_domain, config))

    max_pending_futures = _effective_pending_future_limit(
        job_count=len(jobs),
        max_workers=config.max_workers,
        configured_limit=config.max_pending_futures,
    )
    chunk_results = _run_bounded_process_chunks(
        jobs,
        max_workers=config.max_workers,
        max_pending_futures=max_pending_futures,
    )
    grouped_results = [
        (list(indices), result)
        for indices, result in zip(chunk_indices, chunk_results, strict=True)
    ]
    result = _combine_sparse_waveform_group_results(
        grouped_results,
        sparse_batch,
        device=torch.device("cpu"),
    )
    _validate_native_cpu_result(result)

    rest_steps = [
        _scalar_result_count(chunk_result, "rest_steps") for chunk_result in chunk_results
    ]
    result["rest_steps"] = torch.tensor(max(rest_steps), device="cpu")
    result["cpu_runtime"] = "native_cpu_full_processes"
    result["process_start_method"] = "spawn"
    result["process_worker_threads"] = torch.tensor(1, device="cpu")
    result["process_workers"] = torch.tensor(config.max_workers, device="cpu")
    result["process_chunk_size"] = torch.tensor(config.chunk_size, device="cpu")
    result["process_chunk_count"] = torch.tensor(len(chunk_indices), device="cpu")
    result["process_chunk_indices"] = chunk_indices
    result["process_max_pending_futures"] = torch.tensor(
        max_pending_futures,
        device="cpu",
    )
    if plan is not None:
        result["resolution_plan"] = plan
    return result
