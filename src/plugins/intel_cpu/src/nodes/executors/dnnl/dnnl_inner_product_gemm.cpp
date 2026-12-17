// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "dnnl_inner_product_gemm.hpp"

#include <algorithm>
#include <cpu/x64/cpu_isa_traits.hpp>
#include <cstddef>
#include <memory>
#include <vector>

#include "memory_desc/blocked_memory_desc.h"
#include "memory_desc/cpu_blocked_memory_desc.h"
#include "memory_desc/cpu_memory_desc_utils.h"
#include "memory_desc/dnnl_memory_desc.h"
#include "nodes/executors/memory_arguments.hpp"
#include "openvino/core/type/element_type.hpp"
#include "utils/general_utils.h"

namespace ov::intel_cpu::utils {

DnnlMemoryDescPtr add_batch_dim(const BlockedMemoryDescPtr& desc, size_t batch_dim) {
    const auto& weights_dims = desc->getShape().getStaticDims();
    const auto& weights_block_dims = desc->getBlockDims();
    const auto& weights_order = desc->getOrder();
    VectorDims new_dims = {batch_dim};
    new_dims.insert(new_dims.end(), weights_dims.begin(), weights_dims.end());
    VectorDims new_block_dims = {batch_dim};
    new_block_dims.insert(new_block_dims.end(), weights_block_dims.begin(), weights_block_dims.end());
    VectorDims new_order(weights_order.size() + 1);
    new_order[0] = 0;
    for (size_t i = 0; i < weights_order.size(); i++) {
        new_order[i + 1] = weights_order[i] + 1;
    }
    auto target_desc =
        std::make_shared<CpuBlockedMemoryDesc>(desc->getPrecision(), Shape(new_dims), new_block_dims, new_order);
    return MemoryDescUtils::convertToDnnlMemoryDesc(target_desc);
}

bool is_supported_compressed_inner_product(size_t IC,
                                           size_t OC,
                                           size_t group_size,
                                           const ov::element::Type& inference_precision) {
    if (!dnnl::impl::cpu::x64::mayiuse(dnnl::impl::cpu::x64::avx2)) {
        return false;
    }

    if (dnnl::impl::cpu::x64::mayiuse(dnnl::impl::cpu::x64::avx512_core_amx) &&
        inference_precision == ov::element::bf16) {
        // OneDNN AMX IP implementation has limited shapes support due to performance considerations. As a
        // current solution conditions below are copied from OneDNN to make sure correct IP impl will be
        // used since fallback one doesn't support weights decompression feature.
        constexpr size_t simd_width = 16;
        constexpr size_t vnni_factor = 2;
        constexpr size_t max_size = 512;
        constexpr size_t amx_row = vnni_factor * simd_width;

        if ((IC <= amx_row && OC <= amx_row) || (IC <= max_size && OC <= max_size && IC % amx_row != 0)) {
            return false;
        }
    }

    if (group_size == 0 || IC % group_size != 0) {
        return false;  // sanity check IC must be evenly divided by the group size
    }

    if (group_size < 4) {
        return false;  // minimal group size should be 4
    }

    return OC != 1;
}

bool supports_inner_product(const MemoryDescArgs& descs) {
    // Allow empty (dynamic) src descriptor — actual type is resolved at createPrimitive time
    if (descs.contains(ARG_SRC) && !descs.at(ARG_SRC)->empty()) {
        const auto src_prc = descs.at(ARG_SRC)->getPrecision();
        if (!any_of(src_prc, ov::element::f32, ov::element::bf16)) {
            return false;
        }
    }
    // For compressed (int) weights, require AVX2
    if (descs.contains(ARG_WEI) && !descs.at(ARG_WEI)->empty()) {
        const auto wei_prc = descs.at(ARG_WEI)->getPrecision();
        const auto compressed_types = supported_compressed_weights_types();
        if (std::find(compressed_types.begin(), compressed_types.end(), wei_prc) != compressed_types.end()) {
            if (!dnnl::impl::cpu::x64::mayiuse(dnnl::impl::cpu::x64::avx2)) {
                return false;
            }
        }
    }
    return true;
}

}  // namespace ov::intel_cpu::utils
