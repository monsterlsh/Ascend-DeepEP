// Copyright (c) 2026, Lu Lu
// Modified by SimpleBright_Man 2026

/*!
 * \file mc2_moe_context.h
 * \brief
 */
#ifndef MC2_MOE_CONTEXT_H
#define MC2_MOE_CONTEXT_H
#include <cstdint>

namespace Mc2Aclnn {
constexpr uint32_t HCCL_MAX_RANK_SIZE = 1024;

struct Mc2MoeContext {
    uint32_t epRankId;
    uint32_t rankSizePerServer;
    uint64_t kfcContextAddr;  // host kfc方案中，需要传递通信API所需的地址
    uint64_t epHcclBuffer_[HCCL_MAX_RANK_SIZE];
    uint64_t hcommHandle_[HCCL_MAX_RANK_SIZE];  // 支持ROCE或者URMA
};

// MTE plans append their immutable calibrated table to the private peer context.
// GM-to-UB DataCopy requires a 32-byte aligned source.
constexpr uint32_t MTE_GELU_LUT_OFFSET = (sizeof(Mc2MoeContext) + 31U) / 32U * 32U;
constexpr uint32_t MteContextBytes(uint16_t lutWords)
{
    return lutWords ? MTE_GELU_LUT_OFFSET + lutWords * sizeof(uint32_t) : sizeof(Mc2MoeContext);
}

struct MoeCommContext {
    uint32_t epRankId;
    uint32_t rankSizePerServer;
    uint64_t epHcclBuffer[HCCL_MAX_RANK_SIZE];
    uint64_t hcommHandle[HCCL_MAX_RANK_SIZE];  // 支持ROCE或者URMA
    uint32_t channelsPerRank;
};
}  // namespace Mc2Aclnn

#endif  // MC2_MOE_CONTEXT_H
