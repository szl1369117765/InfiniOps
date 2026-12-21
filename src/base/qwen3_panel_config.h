#pragma once
#include "operator.h"

namespace infini::ops {
// Explicit 16 x 16 tiled W8A8 weight storage for Qwen3 attention.
// Ordinary [N, K] tensors must continue to use the channel-major path.
class Qwen3PanelConfig final : public Config {
 public:
  std::unique_ptr<Config> Clone() const override {
    return std::make_unique<Qwen3PanelConfig>(*this);
  }
};
}  // namespace infini::ops
