#pragma once
#include "operator.h"
namespace infini::ops {
// Qwen3 TP8 W8A8 four-row decode. The weights argument contains BF16
// router logits and indices is a dedicated output buffer for the selected IDs.
class Qwen3RouteConfig final : public Config {
 public:
  std::unique_ptr<Config> Clone() const override {
    return std::make_unique<Qwen3RouteConfig>(*this);
  }
  bool requires_config_aware_provider() const override { return true; }
};
}  // namespace infini::ops
