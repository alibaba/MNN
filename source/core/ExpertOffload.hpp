//
//  ExpertOffload.hpp
//  MNN
//
//  Created by MNN on 2026/12/18.
//  Copyright © 2026, Alibaba Group Holding Limited
//

#ifndef MNN_EXPERT_OFFLOAD_HPP
#define MNN_EXPERT_OFFLOAD_HPP

#ifdef MNN_EXPERT_STREAMING
#include "core/Backend.hpp"
#include "core/ModuleContext.hpp"
#include "core/OffloadWeights.hpp"
#include <MNN/Interpreter.hpp>
#include <mutex>

namespace MNN {

// The primary runtime describes the artifact before ordinary mmap hints are installed.
struct ExpertWeightLayout {
    uint32_t id = 0;
    bool mapStaticWeights = false;
    bool useLegacyPath = false;
};

// Optional static pool. Owner numbering includes fallback ops to keep cache replay deterministic.
class StaticWeightMapping {
public:
    virtual ~StaticWeightMapping() = default;
    virtual void begin(Backend& backend) = 0;
    virtual void end(Backend& backend, bool keep) = 0;
    virtual ErrorCode finish(Backend& backend, const OffloadWeights& weights) = 0;
};

// Expert-only backends prepare the banks and record just the raw ranges they replaced.
class WeightStreamingResource {
public:
    explicit WeightStreamingResource(MNNForwardType type) : backendType(type) {}
    virtual ~WeightStreamingResource() = default;
    virtual ErrorCode prepare(Backend& backend, const std::vector<const Op*>& banks, const std::string& source) = 0;
    virtual StaticWeightMapping* staticMapping() { return nullptr; }

    const MNNForwardType backendType;
    std::vector<OffloadWeights::Range> replacedRanges;
};

// Runtime residency and prefetch tuning parameters for expert streaming.
struct ExpertStreamingConfig {
    int64_t budgetBytes = 0;
    int ioThreads = 7;
    int prefetchTopK = 4;
    int prefetchMinLayer = 3;
};

// Owned by the ModuleContext shared by the model and its clones. The policy keeps the same file through sealing and publication.
class MNN_PUBLIC WeightStreamingPolicy {
public:
    struct Failure {
        ErrorCode code = NO_ERROR;
        std::string bank, stage;
    };

    WeightStreamingPolicy(const ExpertStreamingConfig& config, std::shared_ptr<OffloadWeights> file, bool mapStatic)
        : config(config), weights(std::move(file)), mapStaticWeights(mapStatic) {}
    static uint8_t policyId;
    static WeightStreamingPolicy* fromBackend(const Backend* backend) {
        const auto& context = backend->getModuleContext();
        return context ? context->get<WeightStreamingPolicy>() : nullptr;
    }
    std::string externalLocator() const { return rawSource ? *rawSource : std::string(); }
    void fail(ErrorCode code, const std::string& bank, const std::string& stage);
    Failure failure() const;

    const ExpertStreamingConfig config;
    const std::shared_ptr<OffloadWeights> weights;
    const bool mapStaticWeights;
    std::shared_ptr<const std::string> rawSource;
    std::unique_ptr<WeightStreamingResource> resource;

private:
    mutable std::mutex mMutex;
    Failure mFailure;
};

class MNN_PUBLIC ExpertOffloadLoader {
public:
    ExpertOffloadLoader() = default;
    ExpertOffloadLoader(const ExpertOffloadLoader&) = delete;
    ExpertOffloadLoader& operator=(const ExpertOffloadLoader&) = delete;

    struct OffloadSpec {
        std::string artifactPath;
        const uint8_t* graphBytes = nullptr;
        size_t graphSize = 0;
        std::string sourcePath;
        uint64_t sourceOffset = 0;
        uint64_t sourceLength = 0;
        std::string sourceFilePath;
        ExpertStreamingConfig config;
        uint64_t extraRawOffset = 0;
        uint64_t extraRawSize = 0;
    };
    static ErrorCode queryLayout(const RuntimeInfo& runtimes, const BackendConfig& config, ExpertWeightLayout& layout);
    std::unique_ptr<WeightStreamingPolicy> open(const OffloadSpec& spec, const RuntimeInfo& runtimes,
                                               const BackendConfig& config, ErrorCode& error);
    ErrorCode finalize(WeightStreamingPolicy& policy);
    ErrorCode publish(const WeightStreamingPolicy& policy);

private:
    uint64_t mSourceIdentity = 0;
    std::string mSourcePath;
    uint64_t mSourceOffset = 0;
    uint64_t mSourceLength = 0;
    std::vector<OffloadWeights::Range> mRawCandidates;
    std::vector<OffloadWeights::Range> mRequiredRaw;
};

} // namespace MNN
#endif
#endif
