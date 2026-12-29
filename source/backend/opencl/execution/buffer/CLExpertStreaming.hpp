//
//  CLExpertStreaming.hpp
//  MNN
//
//  Created by MNN on 2026/12/25.
//  Copyright © 2026, Alibaba Group Holding Limited
//

#ifndef MNN_CL_EXPERT_STREAMING_HPP
#define MNN_CL_EXPERT_STREAMING_HPP

#include "backend/opencl/core/OpenCLBackend.hpp"
#include "core/ExpertOffload.hpp"
#include "core/ExpertScheduler.hpp"
#include "core/IndexedLinearCommon.hpp"
#include <climits>

namespace MNN {
namespace OpenCL {

// The scheduler owns residency. Host staging and device buffers are shared by all banks and clones.
struct CLExpertPool {
    struct Bank {
        int bits, groups;
        ExpertScheduler::SliceSizes sizes;
        int64_t stride() const { return sizes[0] + sizes[1] + sizes[2]; }
    };
    ExpertWeightReader reader;
    std::map<std::string, int> indices;
    std::vector<Bank> banks;
    std::vector<uint8_t> staging;
    std::vector<ExpertScheduler::SlotStorage> slots;
    std::array<std::shared_ptr<cl::Buffer>, 3> device;
    size_t recordStride = 0;
    std::shared_ptr<void> svm;
    // Protected by the scheduler lease. Failed unmap leaves host ownership uncertain.
    bool unmapFailed = false;
    int activeBank = -1;
    std::vector<int> uploaded;
    std::unique_ptr<ExpertScheduler> scheduler;
};

struct CLStreamingResource final : WeightStreamingResource {
    explicit CLStreamingResource(WeightStreamingPolicy& owner) : WeightStreamingResource(MNN_FORWARD_OPENCL), policy(owner) {}
    WeightStreamingPolicy& policy;
    std::shared_ptr<CLExpertPool> pool;
    using Source = IndexedLinearCommon::ExpertBankSource;
    using Bank = CLExpertPool::Bank;

    static bool layout(const Source& desc, int bits, int groups, Bank& bank) {
        const int64_t elements = int64_t(desc.inputChannels) * desc.outputChannels;
        if ((bits != 4 && bits != 8) || groups <= 0 || desc.inputChannels % groups ||
            elements <= 0 || elements > INT_MAX / 4) {
            return false;
        }
        bank = {bits, groups, {{ROUND_UP((elements * bits + 7) / 8, 4),
                                int64_t(desc.outputChannels) * groups * 8, int64_t(desc.outputChannels) * 4}}};
        return true;
    }

    ErrorCode pack(const std::vector<Source>& sources, const std::string& source) {
        FileLoader file(source.c_str(), true);
        std::vector<PackedBank> records(sources.size());
        std::vector<Bank> formats(sources.size());
        for (size_t i = 0; i < sources.size(); ++i) {
            const auto& desc = sources[i];
            IndexedLinearCommon::BankLayout info;
            auto& bank = formats[i];
            auto code = IndexedLinearCommon::inspectExpertBankLayout(file, desc, info);
            if (code != NO_ERROR) {
                return code;
            }
            if (!layout(desc, info.bits, info.blockCount, bank)) {
                return NOT_SUPPORT;
            }
            auto& row = records[i];
            row.name = desc.name;
            row.experts = int(desc.projections.size());
            row.recordStride = bank.stride();
            uint64_t meta[] = {packedSegmentsHash(desc), uint64_t(bank.bits), uint64_t(bank.groups)};
            row.layoutMeta.resize(sizeof(meta));
            ::memcpy(row.layoutMeta.data(), meta, sizeof(meta));
        }
        auto& weights = *policy.weights;
        OffloadWeights::Range section;
        auto code = appendExpertIndex(weights, records, section);
        if (code != NO_ERROR) {
            return code;
        }
        for (size_t i = 0; i < sources.size(); ++i) {
            const auto& desc = sources[i];
            const auto& bank = formats[i];
            const int bytes = (int64_t(desc.inputChannels) * desc.outputChannels * bank.bits + 7) / 8;
            std::vector<float> data(bank.stride() / sizeof(float));
            for (int e = 0; e < records[i].experts; ++e) {
                std::shared_ptr<ConvolutionCommon::Int8Common> q;
                std::vector<float> bias;
                code = IndexedLinearCommon::readOneProjection(file, desc, e, q, bias);
                if (code != NO_ERROR) {
                    return code;
                }
                const int components = q->asymmetric ? 2 : 1;
                const int count = bank.groups * desc.outputChannels;
                const auto* scales = q->getAlphaFloat();
                if (!scales || !q->weight.get() || q->weight.size() < bytes ||
                    (q->canUseInt4 ? 4 : 8) != bank.bits || q->alphaSize != count * components ||
                    bias.size() != size_t(desc.outputChannels)) {
                    return INVALID_VALUE;
                }
                ::memcpy(data.data(), q->weight.get(), bytes);
                float* alpha = data.data() + bank.sizes[0] / sizeof(float);
                for (int j = 0; j < count; ++j) {
                    alpha[j * 2] = q->asymmetric ? scales[j * 2] : 0.0f;
                    alpha[j * 2 + 1] = scales[(j + 1) * components - 1];
                }
                ::memcpy(alpha + count * 2, bias.data(), bias.size() * sizeof(float));
                code = weights.append(data.data(), bank.stride());
                if (code != NO_ERROR) {
                    return code;
                }
                const auto& p = desc.projections[e];
                replacedRanges.emplace_back(p.offset, p.weightBytes + p.alphaBytes + p.biasBytes);
            }
        }
        return weights.setExperts(section) ? NO_ERROR : INVALID_VALUE;
    }

    ErrorCode prepare(Backend& backend, const std::vector<const Op*>& ops, const std::string& source) override {
        auto& clBackend = static_cast<OpenCLBackend&>(backend);
        if (pool || ops.empty() || clBackend.getMemoryType() != BUFFER) {
            return NOT_SUPPORT;
        }
        auto& weights = *policy.weights;
        std::vector<Source> sources(ops.size());
        for (size_t i = 0; i < ops.size(); ++i) {
            auto code = IndexedLinearCommon::buildExpertBankSource(ops[i], sources[i], weights.rawSize());
            if (code != NO_ERROR) {
                return code;
            }
        }
        if (weights.building()) {
            auto code = pack(sources, source);
            if (code != NO_ERROR) {
                policy.fail(code, "", "pack experts");
                return code;
            }
        }
        pool.reset(new CLExpertPool);
        const auto section = weights.experts();
        if (!pool->reader.open(weights.path(), section.offset, section.size, weights.building() ? -1 : weights.descriptor())) {
            return INVALID_VALUE;
        }
        ExpertScheduler::SliceSizes capacity = {};
        int64_t totalExperts = 0;
        for (const auto& desc : sources) {
            const auto* row = pool->reader.find(desc.name);
            uint64_t meta[3];
            if (!row || size_t(row->experts) != desc.projections.size() || row->layoutMeta.size() != sizeof(meta) ||
                !pool->indices.emplace(desc.name, int(pool->banks.size())).second) {
                return INVALID_VALUE;
            }
            ::memcpy(meta, row->layoutMeta.data(), sizeof(meta));
            Bank bank;
            if (meta[0] != packedSegmentsHash(desc) || meta[1] > 8 || meta[2] > INT_MAX ||
                !layout(desc, int(meta[1]), int(meta[2]), bank) || row->recordStride != bank.stride()) {
                return INVALID_VALUE;
            }
            pool->banks.push_back(bank);
            totalExperts += row->experts;
            for (int j = 0; j < 3; ++j) {
                capacity[j] = std::max(capacity[j], bank.sizes[j]);
            }
        }
        const int64_t stride = capacity[0] + capacity[1] + capacity[2];
        const auto budget = policy.config.budgetBytes;
        auto runtime = clBackend.getOpenCLRuntime();
        int64_t limit = std::min<int64_t>(totalExperts, budget > 0 ? budget / (2 * stride) : 8);
        for (auto size : capacity) {
            limit = std::min<int64_t>(limit, runtime->maxAllocSize() / size);
        }
        if (limit <= 0 || limit >= INT_MAX || uint64_t(limit) > SIZE_MAX / stride) {
            return OUT_OF_MEMORY;
        }
        const int n = int(limit);
        // Mali can read the packed record directly from a host-mappable buffer. Keep the
        // same slot count as the staged path and fall back if a single allocation won't fit.
#ifdef MNN_OPENCL_SVM_ENABLE
        if (runtime->getGpuType() == MALI && uint64_t(n * stride) <= runtime->maxAllocSize() &&
            (runtime->getSvmCapabilities() & CL_DEVICE_SVM_COARSE_GRAIN_BUFFER)) {
            auto ctx = runtime->context();
            auto memory = clSVMAlloc(ctx.get(), CL_MEM_READ_WRITE, n * stride, 0);
            if (memory) {
                pool->svm.reset(memory, [ctx](void* ptr) { clSVMFree(ctx.get(), ptr); });
                pool->recordStride = stride;
            }
        }
#endif
        if (!pool->svm && runtime->getGpuType() == MALI && uint64_t(n * stride) <= runtime->maxAllocSize()) {
            cl_int err;
            auto storage = std::make_shared<cl::Buffer>(runtime->context(), CL_MEM_READ_ONLY | CL_MEM_ALLOC_HOST_PTR,
                                                        n * stride, nullptr, &err);
            if (err == CL_SUCCESS) {
                pool->device.fill(storage);
                pool->recordStride = stride;
            }
        }
        for (int j = 0; !pool->recordStride && j < 3; ++j) {
            cl_int err;
            pool->device[j].reset(new cl::Buffer(runtime->context(), CL_MEM_READ_ONLY, n * capacity[j], nullptr, &err));
            if (err != CL_SUCCESS) {
                return OUT_OF_MEMORY;
            }
        }
        if (!pool->recordStride) {
            pool->staging.resize(n * stride);
        }
        pool->slots.resize(n);
        pool->uploaded.resize(n, -1);
        pool->scheduler.reset(new ExpertScheduler(pool->reader, policy.config.ioThreads));
        pool->scheduler->configureSlots(n, 0, capacity, {});
        auto ptr = pool->staging.data();
        for (int slot = 0; !pool->recordStride && slot < n; ++slot) {
            for (int j = 0; j < 3; ++j) {
                pool->slots[slot][j] = ptr;
                ptr += capacity[j];
            }
            pool->scheduler->setSlotStorage(slot, pool->slots[slot]);
        }
        for (size_t i = 0; i < sources.size(); ++i) {
            if (!pool->scheduler->addBankLocked(*pool->reader.find(sources[i].name), pool->banks[i].sizes)) {
                return INVALID_VALUE;
            }
        }
        return NO_ERROR;
    }
};

} // namespace OpenCL
} // namespace MNN
#endif
