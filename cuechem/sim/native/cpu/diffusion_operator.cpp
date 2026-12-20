// Diffusion operator (CPU): block assembly and the block matrix-vector product.
#include "diffusion_operator_cpu.h"

#include <cstdint>

namespace cuechem::cpu {
namespace {

using torch::indexing::None;
using torch::indexing::Slice;

torch::Tensor block_bmm(const torch::Tensor& blocks, const torch::Tensor& vectors) {
  if (blocks.size(1) == 0) {
    return torch::zeros_like(vectors);
  }
  const int64_t batch = blocks.size(0);
  const int64_t block_count = blocks.size(1);
  const int64_t species = blocks.size(2);
  return torch::bmm(
             blocks.reshape({batch * block_count, species, species}),
             vectors.reshape({batch * block_count, species, 1}))
      .reshape({batch, block_count, species});
}

}  // namespace

DiffusionBlocks build_diffusion_blocks(
    const SparseCvInputs& in,
    const SurfaceMaps& maps,
    int64_t nodes) {
  const auto& diffusion = in.diffusion;
  const int64_t batch = diffusion.size(0);
  auto lower_scale = in.lower_coeff.view({batch, nodes, 1});
  auto diag_scale = in.diag_coeff.view({batch, nodes, 1});
  auto upper_scale = in.upper_coeff.view({batch, nodes, 1});
  auto lower_all = torch::diag_embed(diffusion.unsqueeze(1) * lower_scale);
  auto diag_all = torch::diag_embed(diffusion.unsqueeze(1) * diag_scale);
  auto upper_all = torch::diag_embed(diffusion.unsqueeze(1) * upper_scale);
  auto diag_blocks = diag_all.clone();
  auto lower_blocks = lower_all.index({Slice(), Slice(1, None), Slice(), Slice()}).clone();
  auto upper_blocks = upper_all.index({Slice(), Slice(None, -1), Slice(), Slice()}).clone();
  auto source_blocks = torch::zeros(
      {batch, nodes, diffusion.size(1)},
      diffusion.options());
  diag_blocks.index_put_(
      {Slice(), 0, Slice(), Slice()},
      torch::bmm(lower_all.index({Slice(), 0, Slice(), Slice()}), maps.first) +
          diag_all.index({Slice(), 0, Slice(), Slice()}));
  if (nodes > 1) {
    upper_blocks.index_put_(
        {Slice(), 0, Slice(), Slice()},
        upper_all.index({Slice(), 0, Slice(), Slice()}) +
            torch::bmm(lower_all.index({Slice(), 0, Slice(), Slice()}), maps.second));
  }
  source_blocks.index_put_(
      {Slice(), -1, Slice()},
      torch::bmm(
          upper_all.index({Slice(), -1, Slice(), Slice()}),
          in.bulk.unsqueeze(-1))
          .squeeze(-1));
  return {diag_blocks, lower_blocks, upper_blocks, source_blocks};
}

torch::Tensor apply_block_operator(
    const torch::Tensor& state,
    const DiffusionBlocks& blocks) {
  auto result = block_bmm(blocks.diag, state);
  if (blocks.lower.size(1) > 0) {
    result.index_put_(
        {Slice(), Slice(1, None), Slice()},
        result.index({Slice(), Slice(1, None), Slice()}) +
            block_bmm(blocks.lower, state.index({Slice(), Slice(None, -1), Slice()})));
    result.index_put_(
        {Slice(), Slice(None, -1), Slice()},
        result.index({Slice(), Slice(None, -1), Slice()}) +
            block_bmm(blocks.upper, state.index({Slice(), Slice(1, None), Slice()})));
  }
  return result;
}

}  // namespace cuechem::cpu
