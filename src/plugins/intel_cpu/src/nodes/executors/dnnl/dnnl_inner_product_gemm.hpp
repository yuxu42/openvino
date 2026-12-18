// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstddef>

#include "memory_desc/blocked_memory_desc.h"
#include "memory_desc/dnnl_memory_desc.h"
#include "nodes/executors/memory_arguments.hpp"
#include "nodes/executors/type_mask.hpp"
#include "openvino/core/type/element_type.hpp"

namespace ov::intel_cpu::utils {

// Prepend a batch dimension to a blocked descriptor, keeping the inner blocking untouched. Used to
// describe a batch of per-group weights / scales / zero points which oneDNN itself is unaware of.
DnnlMemoryDescPtr add_batch_dim(const BlockedMemoryDescPtr& desc, size_t batch_dim);

// Whether the GatherMatmul / GroupedMatMul executors can handle the source / weights descriptors:
// f32 / bf16 source, and AVX2 for compressed (u3 / u4 / i4 / u8 / i8) weights. Empty (dynamic)
// descriptors are accepted, they are resolved at createPrimitive time.
bool supports_inner_product(const MemoryDescArgs& descs);

// Legacy oneDNN inner_product shape limits retained for GatherMatmul / GroupedMatMul decompression:
// AVX2, AMX shape limits (bf16 inference), IC % group_size == 0, group_size >= 4, OC != 1.
// Keep all oneDNN related restrictions here. Always false on non-x64.
bool is_supported_compressed_inner_product(size_t IC,
                                           size_t OC,
                                           size_t group_size,
                                           const ov::element::Type& inference_precision);

// Single source of truth for the types the oneDNN matmul based executors (GatherMatmul, GroupedMatMul)
// accept on x64. Used by the nodes, supports_inner_product() and the executors' type mappings.
inline ov::element::TypeVector supported_compressed_weights_types() {
    using ov::element::Type_t;
    return {Type_t::u8, Type_t::i8, Type_t::u4, Type_t::i4, Type_t::u3};
}

// @todo enable for bf16 as well
// after EnforceInferencePrecision is replaced with ConvertPrecision
inline ov::element::TypeVector supported_compressed_activations_types() {
    return {ov::element::f32};
}

// The same set of weights types as a TypeMask value, for use in type mappings
inline uint64_t supported_compressed_weights_mask() {
    uint64_t mask = 0;
    for (const auto& prc : supported_compressed_weights_types()) {
        mask |= TypeMask(prc).value;
    }
    return mask;
}

}  // namespace ov::intel_cpu::utils
