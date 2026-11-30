#pragma once
// Counters returned by the native CV loop as an int64 [kStatsCount] tensor;
// the order must match _NATIVE_STATS in cuEChem.sim.driver.
#include <cstdint>

namespace cuechem {

enum StatsSlot : int64_t {
  kBlockSolveCalls = 0,        // block-tridiagonal solves
  kReactionCalls,              // mass-action source/Jacobian evaluations
  kFullLoopSteps,              // substeps of the rest and scan phases
  kLinearSystems,              // dense linear systems solved
  kFusedCoupledSteps,          // coupled steps taken by the fused kernel
  kNewtonIterations,
  kNewtonIterationsMax,        // largest iteration count of one step
  kNewtonConvergedSteps,
  kAttemptedCaseSteps,         // per-lane coupled-step attempts
  kAcceptedCaseSteps,
  kRejectedCaseSteps,
  kSubdivisionRetries,         // per-lane retries on a halved step
  kSubstepsBelowDepthZero,     // accepted substeps inside a subdivision
  kSubdivisionMaxDepth,        // deepest subdivision reached
  kExhaustedCaseSteps,         // lanes quarantined after the deepest subdivision
  kNonfiniteRejectedCaseSteps, // rejections caused by non-finite trial states
  kBeFallbackAttempts,         // per-lane same-step CN-to-BE retries
  kBeFallbackAccepted,         // accepted same-step CN-to-BE retries
  kStatsCount
};

// Host-side accumulator of the counters (CPU and CUDA loops), by StatsSlot.
struct StatsCounters {
  int64_t value[kStatsCount] = {};

  int64_t& operator[](StatsSlot slot) { return value[slot]; }
  int64_t operator[](StatsSlot slot) const { return value[slot]; }
};

}  // namespace cuechem
