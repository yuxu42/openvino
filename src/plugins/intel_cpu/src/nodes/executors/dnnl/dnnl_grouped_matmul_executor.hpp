// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <oneapi/dnnl/dnnl.hpp>

#include "cpu_memory.h"
#include "cpu_types.h"
#include "nodes/executors/executor.hpp"
#include "nodes/executors/grouped_matmul_config.hpp"
#include "nodes/executors/memory_arguments.hpp"
#include "onednn/iml_type_mapper.h"

namespace ov::intel_cpu {

// GroupedMatMul on top of oneDNN matmul: every group is an independent [rows, K] x [K, N] matmul over its
// own slice of the repacked weights (and, for compressed weights, its own slice of the scales / zero points).
class GroupedMatMulDnnlExecutor : public Executor {
public:
    // How a weights decompression parameter (scales or zero points) is described to oneDNN
    enum class DecompKind : uint8_t {
        none,     // no such parameter
        scalar,   // a single value for the whole [K, N] weights of a group (mask 0)
        grouped,  // one value per (K group, N): [groups, N] per group
    };
    struct DecompInfo {
        DecompKind kind = DecompKind::none;
        size_t groups = 0;  // number of K groups, meaningful for DecompKind::grouped only
    };

    static bool supports(const GroupedMatMulConfig& config);

    GroupedMatMulDnnlExecutor(const GroupedMatMulAttrs& attrs,
                              const MemoryArgs& memory,
                              const ExecutorContext::CPtr& context);

    bool update(const MemoryArgs& memory) override;
    void execute(const MemoryArgs& memory) override;
    [[nodiscard]] impl_desc_type implType() const override;

private:
    struct MatMulKey;
    class MatMul;
    using MatMulPtr = std::shared_ptr<MatMul>;

    // The matmul for a group of `rows` rows, taken from the runtime cache and created on
    // first use. See the comment on the definition for why this happens during execute().
    MatMulPtr impl_for(Dim rows);

    ExecutorContext::CPtr m_context;

    // Weights repacked to [G, (blocked K x N)] in the layout the M = 1 primitive chose, and the decompression
    // parameters prepared as [G, groups, N] (grouped) or [G, 1] (scalar). Scales are f32, zero points s32.
    MemoryPtr m_weights_memory;
    MemoryPtr m_scales_memory;
    MemoryPtr m_zp_memory;

    // Everything of the primitive key except the number of rows
    dnnl::memory::desc m_weights_md;  // concrete [K, N] layout chosen by oneDNN
    dnnl::memory::data_type m_src_data_type = dnnl::memory::data_type::undef;
    dnnl::memory::data_type m_dst_data_type = dnnl::memory::data_type::undef;
    DecompInfo m_scales_info;
    DecompInfo m_zp_info;
    dnnl::memory::dim m_K = 0;

    // true for the 3D x 3D form: mat_a is [G, M, K] and every group owns exactly M rows.
    // false for the 2D x 3D form: mat_a is [T, K] and the row ranges come from the offsets input.
    bool m_is_batched = false;
    impl_desc_type m_impl_type = impl_desc_type::unknown;
};

}  // namespace ov::intel_cpu
