#ifndef INFINI_OPS_HYGON_WAVE_TOPK_CUH_
#define INFINI_OPS_HYGON_WAVE_TOPK_CUH_

namespace infini::ops::topk_softmax_detail {

template <typename Input, typename Index>
__global__ void HygonWaveTopkSoftmax(const Input *logits, float *weights,
                                     Index *indices, int32_t *token_expert_indices,
                                     int32_t num_tokens, int32_t topk, bool renormalize) {
    constexpr int kWave = 64;
    constexpr auto kMask = 0xffffffffffffffffull;
    const int lane = threadIdx.x;
    const int token = blockIdx.x;
    const auto *row = logits + static_cast<int64_t>(token) * 128;
    auto *out_weights = weights + static_cast<int64_t>(token) * topk;
    auto *out_indices = indices + static_cast<int64_t>(token) * topk;
    auto *out_sources = token_expert_indices + static_cast<int64_t>(token) * topk;

    const float low = ToFloat<Device::Type::kHygon>(row[lane]);
    const float high = ToFloat<Device::Type::kHygon>(row[lane + kWave]);
    float largest = fmaxf(-FLT_MAX, fmaxf(low, high));
    for (int d = 32; d > 0; d /= 2) {
        largest = fmaxf(largest, __shfl_xor_sync(kMask, largest, d, kWave));
    }
    const float a = expf(low - largest);
    const float b = expf(high - largest);
    float sum = a + b;
    for (int d = 32; d > 0; d /= 2) {
        sum += __shfl_xor_sync(kMask, sum, d, kWave);
    }

    float weight0 = a / sum, weight1 = b / sum;
    if (!isfinite(weight0)) weight0 = 0.0f;
    if (!isfinite(weight1)) weight1 = 0.0f;
    int index0 = lane, index1 = lane + kWave;
    float selected_sum = 0.0f;
    for (int rank = 0; rank < topk; ++rank) {
        const bool high_is_better = IsBetter(weight1, index1, weight0, index0);
        float score = high_is_better ? weight1 : weight0;
        int index = high_is_better ? index1 : index0;
        for (int d = 32; d > 0; d /= 2) {
            const float other_score = __shfl_xor_sync(kMask, score, d, kWave);
            const int other_index = __shfl_xor_sync(kMask, index, d, kWave);
            if (IsBetter(other_score, other_index, score, index)) {
                score = other_score;
                index = other_index;
            }
        }
        if (lane == 0) {
            out_weights[rank] = score;
            out_indices[rank] = static_cast<Index>(index);
            out_sources[rank] = rank * num_tokens + token;
            selected_sum += score;
        }
        if (index0 == index) index0 = -1;
        if (index1 == index) index1 = -1;
    }
    if (lane == 0 && renormalize && selected_sum > 0.0f) {
        const float inverse_sum = 1.0f / selected_sum;
        for (int rank = 0; rank < topk; ++rank) {
            out_weights[rank] *= inverse_sum;
        }
    }
}

}  // namespace infini::ops::topk_softmax_detail

#endif
