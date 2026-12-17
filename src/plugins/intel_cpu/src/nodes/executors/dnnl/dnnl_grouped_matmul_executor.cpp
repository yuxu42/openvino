// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "dnnl_grouped_matmul_executor.hpp"

#include <oneapi/dnnl/dnnl_common_types.h>
#include <oneapi/dnnl/dnnl_types.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <common/primitive_hashing_utils.hpp>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <oneapi/dnnl/dnnl.hpp>
#include <oneapi/dnnl/dnnl_common.hpp>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "cpu_memory.h"
#include "cpu_types.h"
#include "dnnl_extension_utils.h"
#include "memory_desc/cpu_blocked_memory_desc.h"
#include "memory_desc/cpu_memory_desc.h"
#include "memory_desc/cpu_memory_desc_utils.h"
#include "memory_desc/dnnl_memory_desc.h"
#include "nodes/common/cpu_convert.h"
#include "nodes/executors/common/offset_helper.hpp"
#include "nodes/executors/dnnl/dnnl_inner_product_gemm.hpp"
#include "nodes/executors/dnnl/dnnl_utils.hpp"
#include "nodes/executors/executor.hpp"
#include "nodes/executors/grouped_matmul_config.hpp"
#include "nodes/executors/memory_arguments.hpp"
#include "nodes/reorder.h"
#include "onednn/iml_type_mapper.h"
#include "openvino/core/except.hpp"
#include "openvino/core/type/element_type.hpp"
#include "thread_pool_imp.hpp"
#include "utils/general_utils.h"

namespace ov::intel_cpu {

using DecompInfo = GroupedMatMulDnnlExecutor::DecompInfo;
using DecompKind = GroupedMatMulDnnlExecutor::DecompKind;

// ---- MatMulKey --------------------------------------------------------------

// Identifies a single oneDNN matmul: the [rows, K] source, the [K, N] weights (format `any` while the layout is
// still to be chosen by oneDNN, the concrete one afterwards), the destination type and how the scales / zero
// points of the weights are described.
struct GroupedMatMulDnnlExecutor::MatMulKey {
    dnnl::memory::desc src_md;
    dnnl::memory::desc weights_md;
    dnnl::memory::data_type dst_dt = dnnl::memory::data_type::undef;
    DecompInfo scales;
    DecompInfo zp;

    [[nodiscard]] size_t hash() const {
        using namespace dnnl::impl;
        using namespace dnnl::impl::primitive_hashing;

        size_t seed = 0;
        seed = hash_combine(seed, get_md_hash(*src_md.get()));
        seed = hash_combine(seed, get_md_hash(*weights_md.get()));
        seed = hash_combine(seed, static_cast<size_t>(dst_dt));
        seed = hash_combine(seed, static_cast<size_t>(scales.kind));
        seed = hash_combine(seed, scales.groups);
        seed = hash_combine(seed, static_cast<size_t>(zp.kind));
        seed = hash_combine(seed, zp.groups);
        return seed;
    }

    bool operator==(const MatMulKey& rhs) const {
        return src_md == rhs.src_md && weights_md == rhs.weights_md && dst_dt == rhs.dst_dt &&
               scales.kind == rhs.scales.kind && scales.groups == rhs.scales.groups && zp.kind == rhs.zp.kind &&
               zp.groups == rhs.zp.groups;
    }
};

// ---- MatMul (oneDNN matmul wrapper) -----------------------------------------

// A single oneDNN matmul with detached memory handles, so it can be re-executed against arbitrary
// src / weights / dst / scales / zero points pointers (one call per group).
class GroupedMatMulDnnlExecutor::MatMul {
public:
    MatMul() = delete;
    MatMul(const MatMul&) = delete;
    MatMul(MatMul&&) = delete;
    MatMul& operator=(const MatMul&) = delete;
    MatMul& operator=(MatMul&&) = delete;
    ~MatMul() = default;

    MatMul(const dnnl::engine& eng, const std::shared_ptr<ThreadPool>& thread_pool, const MatMulKey& key)
        : m_stream(make_stream(eng, thread_pool)) {
        const auto& src_md = key.src_md;
        const auto& weights_md = key.weights_md;

        // matmul weights are [K, N]
        const auto K = weights_md.get_dims()[0];
        const auto N = weights_md.get_dims()[1];
        const auto M = src_md.get_dims()[0];

        if (key.scales.kind != DecompKind::none) {
            init_w_scales(key.scales, K, N);
            if (key.zp.kind != DecompKind::none) {
                init_w_zp(key.zp, K, N);
            }
        }

        // Weights decompression: integer weights are converted on the fly to the source precision
        using dt = dnnl::memory::data_type;
        if (any_of(weights_md.get_data_type(), dt::s8, dt::u8, dt::s4, dt::u4, dt::u3, dt::u2)) {
            m_attr.set_fpmath_mode(dnnl::fpmath_mode::any, true);
        }

        m_input_md = src_md;
        m_output_md = dnnl::memory::desc(dnnl::memory::dims({M, N}), key.dst_dt, dnnl::memory::format_tag::ab);

        // There is no bias in GroupedMatMul
        auto prim_desc =
            dnnl::matmul::primitive_desc(eng, m_input_md, weights_md, dnnl::memory::desc(), m_output_md, m_attr);

        m_impl_type = parse_impl_name(prim_desc.impl_info_str());
        m_wei_md = prim_desc.weights_desc();
        m_prim = dnnl::matmul(prim_desc);

        dnnl::memory inp_memory(m_input_md, eng, DNNL_MEMORY_NONE);
        dnnl::memory out_memory(m_output_md, eng, DNNL_MEMORY_NONE);
        dnnl::memory wei_memory(m_wei_md, eng, DNNL_MEMORY_NONE);
        m_args.insert({DNNL_ARG_SRC, inp_memory});
        m_args.insert({DNNL_ARG_WEIGHTS, wei_memory});
        m_args.insert({DNNL_ARG_DST, out_memory});
        if (key.scales.kind != DecompKind::none) {
            m_args.insert({DNNL_ARG_ATTR_SCALES | DNNL_ARG_WEIGHTS, dnnl::memory(m_scale_md, eng, DNNL_MEMORY_NONE)});
            if (key.zp.kind != DecompKind::none) {
                m_args.insert(
                    {DNNL_ARG_ATTR_ZERO_POINTS | DNNL_ARG_WEIGHTS, dnnl::memory(m_zp_md, eng, DNNL_MEMORY_NONE)});
            }
        }
    }

    void exec(void* src, void* dst, void* weight, void* scale = nullptr, void* zp = nullptr) {
        m_args[DNNL_ARG_SRC].set_data_handle(src);
        m_args[DNNL_ARG_DST].set_data_handle(dst);
        m_args[DNNL_ARG_WEIGHTS].set_data_handle(weight);
        if (scale) {
            m_args[DNNL_ARG_ATTR_SCALES | DNNL_ARG_WEIGHTS].set_data_handle(scale);
        }
        if (zp) {
            m_args[DNNL_ARG_ATTR_ZERO_POINTS | DNNL_ARG_WEIGHTS].set_data_handle(zp);
        }
        m_prim.execute(m_stream, m_args);
    }

    [[nodiscard]] dnnl::memory::desc get_weights_md() const {
        return m_wei_md;
    }
    [[nodiscard]] impl_desc_type get_impl_type() const {
        return m_impl_type;
    }

private:
    // Scales are f32: a single value (mask 0) or one value per (K group, N) as [K / group_size, N]
    void init_w_scales(const DecompInfo& info, dnnl::memory::dim K, dnnl::memory::dim N) {
        constexpr auto data_type = dnnl::memory::data_type::f32;
        if (info.kind == DecompKind::scalar) {
            m_attr.set_scales(DNNL_ARG_WEIGHTS, 0, {}, data_type);
            m_scale_md = dnnl::memory::desc({1}, data_type, dnnl::memory::format_tag::a);
            return;
        }
        const auto k_group = get_k_group(info, K);
        m_attr.set_scales(DNNL_ARG_WEIGHTS, get_mask(info), {k_group, 1}, data_type);
        m_scale_md = dnnl::memory::desc({static_cast<dnnl::memory::dim>(info.groups), N},
                                        data_type,
                                        dnnl::memory::format_tag::ab);
    }

    // Zero points are s32, laid out like the scales
    void init_w_zp(const DecompInfo& info, dnnl::memory::dim K, dnnl::memory::dim N) {
        constexpr auto data_type = dnnl::memory::data_type::s32;
        if (info.kind == DecompKind::scalar) {
            m_attr.set_zero_points(DNNL_ARG_WEIGHTS, 0, {}, data_type);
            m_zp_md = dnnl::memory::desc({1}, data_type, dnnl::memory::format_tag::a);
            return;
        }
        const auto k_group = get_k_group(info, K);
        m_attr.set_zero_points(DNNL_ARG_WEIGHTS, get_mask(info), {k_group, 1}, data_type);
        m_zp_md = dnnl::memory::desc({static_cast<dnnl::memory::dim>(info.groups), N},
                                     data_type,
                                     dnnl::memory::format_tag::ab);
    }

    // Bit 0 is K, bit 1 is N of the [K, N] weights. A single group over K is a plain per-N (per output channel)
    // parameter, as FullyConnected describes it.
    static int get_mask(const DecompInfo& info) {
        return info.groups > 1 ? ((1 << 0) | (1 << 1)) : (1 << 1);
    }

    static dnnl::memory::dim get_k_group(const DecompInfo& info, dnnl::memory::dim K) {
        const auto groups = static_cast<dnnl::memory::dim>(info.groups);
        OPENVINO_ASSERT(groups > 0 && K % groups == 0, "Incompatible quantization groups ", groups, " for K ", K);
        return K / groups;
    }

    dnnl::stream m_stream;
    dnnl::primitive m_prim;
    dnnl::memory::desc m_input_md;
    dnnl::memory::desc m_output_md;
    dnnl::memory::desc m_wei_md;
    dnnl::memory::desc m_scale_md;
    dnnl::memory::desc m_zp_md;
    dnnl::primitive_attr m_attr;
    std::unordered_map<int, dnnl::memory> m_args;
    impl_desc_type m_impl_type = impl_desc_type::unknown;
};

namespace {

// ---- helpers ----------------------------------------------------------------

// Reads / writes the element at `bit_off` of a little-endian bit stream, the layout OpenVINO and oneDNN share for
// all the sub-byte types (u2, u3, u4, i4, ...); an element may straddle a byte boundary (u3).
inline uint32_t read_bits(const uint8_t* base, size_t bit_off, unsigned bits) {
    const size_t byte = bit_off >> 3U;
    const unsigned shift = bit_off & 7U;
    uint32_t word = base[byte];
    if (shift + bits > 8U) {
        word |= static_cast<uint32_t>(base[byte + 1]) << 8U;
    }
    return (word >> shift) & ((1U << bits) - 1U);
}

// `base` must be zero initialized: the bits are OR-ed in
inline void write_bits(uint8_t* base, size_t bit_off, uint32_t value, unsigned bits) {
    const size_t byte = bit_off >> 3U;
    const unsigned shift = bit_off & 7U;
    base[byte] |= static_cast<uint8_t>(value << shift);
    if (shift + bits > 8U) {
        base[byte + 1] |= static_cast<uint8_t>(value >> (8U - shift));
    }
}

// [G, N, K] -> [G, K, N] for an element type of any width. oneDNN matmul wants [K, N] weights, while GroupedMatMul
// hands over [N, K] ones. The data is dense, so sub-byte elements are moved bit by bit.
struct TransposedWeights {
    DnnlMemoryDescPtr desc;  // plain [G, K, N]
    MemoryPtr memory;
};

TransposedWeights transpose_weights(const MemoryPtr& weights,
                                    size_t G,
                                    size_t N,
                                    size_t K,
                                    const dnnl::engine& eng,
                                    const std::shared_ptr<CpuParallel>& cpu_parallel) {
    const auto precision = weights->getDesc().getPrecision();
    const auto desc = DnnlExtensionUtils::makeDescriptor(dnnl::memory::desc(
        {static_cast<dnnl::memory::dim>(G), static_cast<dnnl::memory::dim>(K), static_cast<dnnl::memory::dim>(N)},
        DnnlExtensionUtils::ElementTypeToDataType(precision),
        dnnl::memory::format_tag::abc));
    auto transposed = std::make_shared<Memory>(eng, desc);
    auto* dst = transposed->getDataAs<uint8_t>();
    const auto* src = weights->getDataAs<const uint8_t>();
    std::memset(dst, 0, transposed->getSize());

    const auto bits = static_cast<unsigned>(precision.bitwidth());
    const size_t group_bits = K * N * bits;
    auto transpose_group = [&](size_t g) {
        if (bits % 8U == 0) {
            const size_t element_size = bits / 8U;
            for (size_t k = 0; k < K; ++k) {
                for (size_t n = 0; n < N; ++n) {
                    std::memcpy(dst + ((g * K + k) * N + n) * element_size,
                                src + ((g * N + n) * K + k) * element_size,
                                element_size);
                }
            }
            return;
        }
        for (size_t k = 0; k < K; ++k) {
            for (size_t n = 0; n < N; ++n) {
                const auto value = read_bits(src, ((g * N + n) * K + k) * bits, bits);
                write_bits(dst, ((g * K + k) * N + n) * bits, value, bits);
            }
        }
    };

    // Groups share no bytes only if a group is a whole number of bytes
    if (group_bits % 8U == 0) {
        cpu_parallel->parallel_for(G, transpose_group);
    } else {
        for (size_t g = 0; g < G; ++g) {
            transpose_group(g);
        }
    }
    return {desc, transposed};
}

// The group-wise broadcastable shape of a scale / zero point tensor: [G | 1, N | 1, K groups | 1], or a plain [1]
struct ParamShape {
    size_t g = 1;
    size_t n = 1;
    size_t k_groups = 1;

    // a single value per group of weights
    [[nodiscard]] bool is_scalar() const {
        return n == 1 && k_groups == 1;
    }
};

ParamShape param_shape(const MemoryPtr& mem, size_t G, size_t N) {
    const auto& dims = mem->getStaticDims();
    ParamShape shape;
    if (dims.size() == 1) {
        OPENVINO_ASSERT(dims[0] == 1, "GroupedMatMul: expect a broadcastable scalar, got ", mem->getShape().toString());
        return shape;
    }
    OPENVINO_ASSERT(dims.size() == 3,
                    "GroupedMatMul: decompression parameters must be [G, N, K groups], got ",
                    mem->getShape().toString());
    OPENVINO_ASSERT((dims[0] == 1 || dims[0] == G) && (dims[1] == 1 || dims[1] == N),
                    "GroupedMatMul: decompression parameters ",
                    mem->getShape().toString(),
                    " do not match the weights with G = ",
                    G,
                    ", N = ",
                    N);
    shape.g = dims[0];
    shape.n = dims[1];
    shape.k_groups = dims[2];
    return shape;
}

// Zero points as plain integers, whatever the storage type is
std::vector<int32_t> read_zero_points(const IMemory& mem) {
    const auto precision = mem.getDesc().getPrecision();
    const size_t count = mem.getShape().getElementsCount();
    const auto* data = static_cast<const uint8_t*>(mem.getData());
    std::vector<int32_t> values(count);

    if (precision.is_real()) {
        std::vector<float> floats(count);
        cpu_convert(data, floats.data(), precision, ov::element::f32, count);
        for (size_t i = 0; i < count; ++i) {
            values[i] = static_cast<int32_t>(std::lround(floats[i]));
        }
        return values;
    }

    const auto bits = static_cast<unsigned>(precision.bitwidth());
    const bool is_signed = precision.is_signed();
    OPENVINO_ASSERT(bits <= 32U, "GroupedMatMul: unsupported zero point precision ", precision);
    for (size_t i = 0; i < count; ++i) {
        if (bits == 32U) {
            values[i] = reinterpret_cast<const int32_t*>(data)[i];
        } else if (bits == 16U) {
            values[i] = is_signed ? static_cast<int32_t>(reinterpret_cast<const int16_t*>(data)[i])
                                  : static_cast<int32_t>(reinterpret_cast<const uint16_t*>(data)[i]);
        } else if (bits == 8U) {
            values[i] = is_signed ? static_cast<int32_t>(reinterpret_cast<const int8_t*>(data)[i])
                                  : static_cast<int32_t>(data[i]);
        } else {
            auto value = static_cast<int32_t>(read_bits(data, i * bits, bits));
            if (is_signed && ((value >> (bits - 1U)) & 1)) {
                value -= static_cast<int32_t>(1U << bits);
            }
            values[i] = value;
        }
    }
    return values;
}

// Materializes a (possibly broadcast) parameter into the dense layout the matmul reads per group:
// [G, groups, N] for DecompKind::grouped (N is the contiguous dimension) and [G, 1] for DecompKind::scalar.
template <typename T>
MemoryPtr expand_param(const std::vector<T>& values,
                       const ParamShape& shape,
                       const DecompInfo& info,
                       size_t G,
                       size_t N,
                       ov::element::Type precision,
                       const dnnl::engine& eng) {
    const bool scalar = info.kind == DecompKind::scalar;
    const auto dims = scalar ? VectorDims{G, 1} : VectorDims{G, info.groups, N};
    auto memory = std::make_shared<Memory>(eng, std::make_shared<CpuBlockedMemoryDesc>(precision, Shape(dims)));
    auto* out = memory->getDataAs<T>();
    for (size_t g = 0; g < G; ++g) {
        const size_t gs = shape.g == 1 ? 0 : g;
        if (scalar) {
            out[g] = values[gs * shape.n * shape.k_groups];
            continue;
        }
        for (size_t group = 0; group < info.groups; ++group) {
            const size_t gr = shape.k_groups == 1 ? 0 : group;
            for (size_t n = 0; n < N; ++n) {
                const size_t ns = shape.n == 1 ? 0 : n;
                out[(g * info.groups + group) * N + n] = values[(gs * shape.n + ns) * shape.k_groups + gr];
            }
        }
    }
    return memory;
}

}  // namespace

// ---- GroupedMatMulDnnlExecutor ----------------------------------------------

bool GroupedMatMulDnnlExecutor::supports(const GroupedMatMulConfig& config) {
    return utils::supports_inner_product(config.descs);
}

GroupedMatMulDnnlExecutor::GroupedMatMulDnnlExecutor([[maybe_unused]] const GroupedMatMulAttrs& attrs,
                                                     const MemoryArgs& memory,
                                                     const ExecutorContext::CPtr& context)
    : m_context(context) {
    // Dynamic quantization of the source (attrs.dynamic_quantization_group_size) is not implemented by oneDNN
    // matmul: the weights are decompressed on the fly and the source keeps its precision. This is only more
    // precise, the results stay within the dynamic quantization tolerance.
    const auto& src_memory = memory.at(ARG_GMM_DATA);
    const auto& weights_memory = memory.at(ARG_GMM_WEIGHTS);
    const auto src_precision = src_memory->getDesc().getPrecision();
    const auto weights_precision = weights_memory->getDesc().getPrecision();
    // The output follows the ARG_DST precision, which can differ from the source (e.g. bf16 -> f32)
    const auto dst_precision = memory.at(ARG_DST)->getDesc().getPrecision();
    m_is_batched = src_memory->getShape().getRank() == 3;

    // GroupedMatMul weights are [G, N, K]
    const auto& wei_dims = weights_memory->getShape().getStaticDims();
    const size_t G = wei_dims[0];
    const size_t N = wei_dims[wei_dims.size() - 2];
    const size_t K = wei_dims[wei_dims.size() - 1];
    m_K = static_cast<dnnl::memory::dim>(K);

    m_src_data_type = DnnlExtensionUtils::ElementTypeToDataType(src_precision);
    m_dst_data_type = DnnlExtensionUtils::ElementTypeToDataType(dst_precision);

    const auto& eng = context->getEngine();
    const auto thread_pool = context->getThreadPool();
    auto cache = context->getRuntimeCache();

    // ---- decompression parameters: describe them to oneDNN, then bring them into the layout it reads
    const auto& scales_mem = memory.at(ARG_GMM_SCALES);
    const auto& zp_mem = memory.at(ARG_GMM_ZP);
    const bool has_scales = scales_mem && !scales_mem->getDesc().empty();
    const bool has_zp = has_scales && zp_mem && !zp_mem->getDesc().empty();

    ParamShape scales_shape;
    ParamShape zp_shape;
    size_t k_groups = 1;
    if (has_scales) {
        scales_shape = param_shape(scales_mem, G, N);
        if (!scales_shape.is_scalar()) {
            k_groups = std::max(k_groups, scales_shape.k_groups);
        }
    }
    if (has_zp) {
        zp_shape = param_shape(zp_mem, G, N);
        if (!zp_shape.is_scalar()) {
            k_groups = std::max(k_groups, zp_shape.k_groups);
        }
    }
    // oneDNN requires the scales and the zero points to be grouped alike: a per-channel (single group) parameter is
    // broadcast along K when the other one is grouped.
    OPENVINO_ASSERT(K % k_groups == 0, "GroupedMatMul: K ", K, " is not divisible by the number of groups ", k_groups);
    for (const auto* shape : {&scales_shape, &zp_shape}) {
        OPENVINO_ASSERT(shape->is_scalar() || any_of(shape->k_groups, size_t{1}, k_groups),
                        "GroupedMatMul: scales and zero points use different groupings");
    }
    auto make_info = [&](bool present, const ParamShape& shape) {
        if (!present) {
            return DecompInfo{};
        }
        return shape.is_scalar() ? DecompInfo{DecompKind::scalar, 0} : DecompInfo{DecompKind::grouped, k_groups};
    };
    m_scales_info = make_info(has_scales, scales_shape);
    m_zp_info = make_info(has_zp, zp_shape);

    // ---- the M = 1 matmul. Created with format_tag::any so oneDNN picks the weights layout: the weights are
    // repacked into it once below, and every other row count is then created against that concrete descriptor.
    const dnnl::memory::desc src_md({1, m_K}, m_src_data_type, dnnl::memory::format_tag::ab);
    const dnnl::memory::desc weights_md({m_K, static_cast<dnnl::memory::dim>(N)},
                                        DnnlExtensionUtils::ElementTypeToDataType(weights_precision),
                                        dnnl::memory::format_tag::any);
    const MatMulKey key{src_md, weights_md, m_dst_data_type, m_scales_info, m_zp_info};
    MatMulPtr gemv_impl;
    std::tie(gemv_impl, std::ignore) = cache->getOrCreate(key, [&eng, &thread_pool](const MatMulKey& k) {
        return std::make_shared<MatMul>(eng, thread_pool, k);
    });

    // Only one value can be reported; the per-group primitives are all matmuls over the same weights, so the
    // implementation family does not vary.
    m_impl_type = gemv_impl->get_impl_type();
    m_weights_md = gemv_impl->get_weights_md();
    // M = 1 is dispatched to the GEMV kernels (avx2 on x64 even on AVX-512 hosts), while the real token chunks run
    // the regular BRGEMM kernels: report the implementation of a representative multi-row chunk, like the former
    // inner_product based executor did. The weights layout (m_weights_md) is shared by all of them.
    constexpr dnnl::memory::dim representative_rows = 64;
    try {
        m_impl_type = impl_for(representative_rows)->get_impl_type();
    } catch (const dnnl::error&) {
        // keep the M = 1 implementation type
    }

    // ---- weights: [G, N, K] -> [G, K, N] -> [G, (blocked K x N)]
    const auto bits = static_cast<unsigned>(weights_precision.bitwidth());
    if (any_of(weights_precision, ov::element::u2, ov::element::u3) && (K * N * bits) % 8 != 0) {
        // Each expert executes a separate Matmul and receives a byte pointer.
        // A dense global packed tensor can start an expert inside a byte;
        // OffsetHelper cannot represent that bit offset. Pack expert planes
        // independently, while reading the original tensor in global bit order.
        const auto group_bytes = m_weights_md.get_size();
        const auto storage_desc = std::make_shared<CpuBlockedMemoryDesc>(
            ov::element::u8, Shape({G, group_bytes}));
        m_weights_memory = std::make_shared<Memory>(eng, storage_desc);
        const auto plain_desc = DnnlExtensionUtils::makeDescriptor(dnnl::memory::desc(
            {static_cast<dnnl::memory::dim>(K), static_cast<dnnl::memory::dim>(N)},
            DnnlExtensionUtils::ElementTypeToDataType(weights_precision),
            dnnl::memory::format_tag::ab));
        const auto group_desc = DnnlExtensionUtils::makeDescriptor(m_weights_md);
        auto* packed = m_weights_memory->getDataAs<uint8_t>();
        const auto* original = weights_memory->getDataAs<const uint8_t>();
        for (size_t g = 0; g < G; ++g) {
            Memory group_source(eng, plain_desc);
            auto* transposed = group_source.getDataAs<uint8_t>();
            std::memset(transposed, 0, group_source.getSize());
            for (size_t k = 0; k < K; ++k) {
                for (size_t n = 0; n < N; ++n) {
                    write_bits(transposed,
                               (k * N + n) * bits,
                               read_bits(original, ((g * N + n) * K + k) * bits, bits),
                               bits);
                }
            }
            Memory group_target(eng, group_desc, packed + g * group_bytes);
            node::Reorder::reorderData(group_source, group_target, cache, thread_pool);
        }
    } else {
        auto target_weights_desc = utils::add_batch_dim(
            MemoryDescUtils::convertToBlockedMemoryDesc(DnnlExtensionUtils::makeDescriptor(m_weights_md)),
            G);
        const auto transposed_weights = transpose_weights(weights_memory, G, N, K, eng, context->getCpuParallel());
        // The transposed copy is temporary: do not key the shared cache on its address.
        m_weights_memory = utils::prepareWeightsMemory(transposed_weights.desc,
                                                       target_weights_desc,
                                                       transposed_weights.memory,
                                                       eng,
                                                       cache,
                                                       nullptr,
                                                       context->getPrivateWeightCache(),
                                                       thread_pool);
    }

    // ---- scales (f32) and zero points (s32) as [G, groups, N] / [G, 1]
    if (has_scales) {
        const size_t count = scales_mem->getShape().getElementsCount();
        std::vector<float> scales(count);
        cpu_convert(scales_mem->getData(),
                    scales.data(),
                    scales_mem->getDesc().getPrecision(),
                    ov::element::f32,
                    count);
        m_scales_memory = expand_param(scales, scales_shape, m_scales_info, G, N, ov::element::f32, eng);
    }
    if (has_zp) {
        m_zp_memory = expand_param(read_zero_points(*zp_mem), zp_shape, m_zp_info, G, N, ov::element::i32, eng);
    }
}

// A group's row count is offsets *data*, which is not valid in prepareParams() (it also doesn't run when only
// the routing changes): so the primitives are taken from the runtime cache in execute().
GroupedMatMulDnnlExecutor::MatMulPtr GroupedMatMulDnnlExecutor::impl_for(Dim rows) {
    const MatMulKey key{
        dnnl::memory::desc({static_cast<dnnl::memory::dim>(rows), m_K}, m_src_data_type, dnnl::memory::format_tag::ab),
        m_weights_md,
        m_dst_data_type,
        m_scales_info,
        m_zp_info};

    const auto& eng = m_context->getEngine();
    const auto thread_pool = m_context->getThreadPool();
    auto [impl, _] = m_context->getRuntimeCache()->getOrCreate(key, [&eng, &thread_pool](const MatMulKey& k) {
        return std::make_shared<MatMul>(eng, thread_pool, k);
    });
    return impl;
}

bool GroupedMatMulDnnlExecutor::update([[maybe_unused]] const MemoryArgs& memory) {
    // The per-group primitives depend on offsets contents, which are not valid here. See impl_for.
    return true;
}

void GroupedMatMulDnnlExecutor::execute(const MemoryArgs& memory) {
    const auto& src_mem = memory.at(ARG_GMM_DATA);
    const auto& dst_mem = memory.at(ARG_DST);
    const auto& offsets_mem = memory.at(ARG_GMM_OFFSETS);

    auto src_offset = OffsetHelper::createOffsetHelper(src_mem);
    auto dst_offset = OffsetHelper::createOffsetHelper(dst_mem);
    auto wei_offset = OffsetHelper::createOffsetHelper(m_weights_memory);
    auto scale_offset = OffsetHelper::createOffsetHelper(m_scales_memory);
    auto zp_offset = OffsetHelper::createOffsetHelper(m_zp_memory);

    const auto& src_shape = src_mem->getStaticDims();
    const size_t G = m_weights_memory->getStaticDims()[0];
    const size_t N = dst_mem->getStaticDims().back();
    const size_t total_rows = m_is_batched ? src_shape[0] * src_shape[1] : src_shape[0];

    // 3D x 3D indexes src / dst as [G, M, ...], 2D x 3D as a flat [T, ...]
    auto src_at = [&](size_t g, size_t row) {
        return m_is_batched ? src_offset(g, row) : src_offset(row);
    };
    auto dst_at = [&](size_t g, size_t row) {
        return m_is_batched ? dst_offset(g, row) : dst_offset(row);
    };

    const int32_t* offsets = nullptr;
    if (!m_is_batched) {
        OPENVINO_ASSERT(offsets_mem && !offsets_mem->getDesc().empty(),
                        "GroupedMatMul: the 2D x 3D form requires the offsets input");
        OPENVINO_ASSERT(offsets_mem->getPrecision() == ov::element::i32,
                        "GroupedMatMul: offsets must be i32, got ",
                        offsets_mem->getPrecision());
        OPENVINO_ASSERT(offsets_mem->getStaticDims()[0] == G,
                        "GroupedMatMul: offsets size ",
                        offsets_mem->getStaticDims()[0],
                        " does not match the number of groups ",
                        G);
        offsets = offsets_mem->getDataAs<int32_t>();
    }

    // impl_for() builds a key and takes the runtime cache lock on every call. Within one execute() most groups
    // repeat a few row counts (on decode nearly all have 1-2 rows), so the primitives are memoized per call, like
    // GatherMatmul does with gemmBySize. Chunks below the smallest granularity use a flat array, larger ones a
    // short linear list. Holding the pointers also keeps the primitives alive if the runtime cache evicts them.
    constexpr size_t small_chunks = 16;
    std::array<MatMulPtr, small_chunks> small_impls{};
    std::vector<std::pair<size_t, MatMulPtr>> large_impls;
    auto get_impl = [&](size_t chunk) -> const MatMulPtr& {
        if (chunk < small_chunks) {
            auto& impl = small_impls[chunk];
            if (!impl) {
                impl = impl_for(chunk);
            }
            return impl;
        }
        for (const auto& entry : large_impls) {
            if (entry.first == chunk) {
                return entry.second;
            }
        }
        return large_impls.emplace_back(chunk, impl_for(chunk)).second;
    };

    // Row range owned by group g. The 2D x 3D offsets are cumulative exclusive end boundaries; the
    // 3D x 3D form gives every group its own M rows, indexed within the group.
    size_t prev_end = 0;
    for (size_t g = 0; g < G; g++) {
        size_t start = 0;
        size_t end = m_is_batched ? src_shape[1] : static_cast<size_t>(offsets[g]);
        if (!m_is_batched) {
            start = prev_end;
            OPENVINO_ASSERT(end >= start && end <= total_rows,
                            "GroupedMatMul: offsets must be non-decreasing and not exceed the row count, got ",
                            end,
                            " after ",
                            start,
                            " for a total of ",
                            total_rows,
                            " rows");
            prev_end = end;
        }
        const size_t rows = end - start;
        if (0 == rows) {
            continue;
        }

        auto* wei = wei_offset(g);
        auto* scale = scale_offset(g);
        auto* zp = zp_offset(g);

        // Rows are contiguous, so the primitives run in place. Padding the tail is not possible (it would read
        // and write past the group), so the rows are split into chunks of the normalizeRowsBucket granularity plus a
        // short tail: this keeps the set of distinct row counts small.
        size_t chunk_start = start;
        size_t remaining = rows;
        while (remaining > 0) {
            const size_t granularity = utils::normalize_rows_bucket_granularity(remaining);
            const size_t chunk = remaining < granularity ? remaining : remaining - remaining % granularity;
            get_impl(chunk)->exec(src_at(g, chunk_start), dst_at(g, chunk_start), wei, scale, zp);
            chunk_start += chunk;
            remaining -= chunk;
        }
    }

    // offsets[G-1] is allowed to be smaller than the token count; the rows past the last group are
    // left untouched by every GEMM, and the reference implementation defines them as zero.
    if (!m_is_batched && (prev_end < total_rows)) {
        const auto dst_element_size = dst_mem->getDesc().getPrecision().size();
        std::memset(dst_at(0, prev_end), 0, (total_rows - prev_end) * N * dst_element_size);
    }
}

impl_desc_type GroupedMatMulDnnlExecutor::implType() const {
    return m_impl_type;
}

}  // namespace ov::intel_cpu
