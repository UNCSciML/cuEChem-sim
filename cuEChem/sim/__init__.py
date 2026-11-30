"""cuEChem.sim: batched FP64 cyclic-voltammetry simulation of reaction mechanisms (CUDA and CPU)."""

from .constants import FARADAY_CONSTANT, GAS_CONSTANT
from .chem_step_bef_CV import (
    ChemicalIntegrationError, ChemicalPreparationCache,
    chem_step_bef_CV, chem_step_bef_CV_batch,
)
from .cpu import CpuCVProcessConfig, simulate_cv_graph_batch_processes
from .mechanism import (
    CVExperiment,
    CVGraphCase,
    EventParticipant,
    GraphValidationError,
    MechanismGraph,
    ReactionEvent,
    StateNode,
    cv_graph_case_from_dict,
    mechanism_graph_from_dict,
)
from .resolution import (
    ResolutionPolicy, ResolutionPlan, CaseResolutionDiagnostics,
    ResolutionWarning, plan_cv_resolution,
)
from .simulate import (
    CudaCVRuntimeConfig,
    CudaCVUnavailableError,
    simulate_cv_graph_batch,
)

__all__ = [
    "chem_step_bef_CV",
    "chem_step_bef_CV_batch",
    "ChemicalIntegrationError",
    "ChemicalPreparationCache",
    "ResolutionPolicy",
    "ResolutionPlan",
    "CaseResolutionDiagnostics",
    "ResolutionWarning",
    "plan_cv_resolution",
    "CudaCVRuntimeConfig",
    "CudaCVUnavailableError",
    "simulate_cv_graph_batch",
    "CpuCVProcessConfig",
    "simulate_cv_graph_batch_processes",
    "cv_graph_case_from_dict",
    "mechanism_graph_from_dict",
    "CVGraphCase",
    "MechanismGraph",
    "StateNode",
    "ReactionEvent",
    "EventParticipant",
    "CVExperiment",
    "GraphValidationError",
    "FARADAY_CONSTANT",
    "GAS_CONSTANT",
]
