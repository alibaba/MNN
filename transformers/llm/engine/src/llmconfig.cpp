#include "llmconfig.hpp"
#include "RuntimeAttr.hpp"
#ifdef MNN_EXPERT_STREAMING
#include "core/ModuleContext.hpp"
#include "core/ExpertOffload.hpp"
#include <sys/stat.h>
#ifdef __APPLE__
#include <TargetConditionals.h>
#if TARGET_OS_IPHONE
#include <os/proc.h>
#endif
#endif
#endif
#include <climits>
#include "core/MNNFileUtils.h"
#include <algorithm>

namespace MNN {
namespace Transformer {
namespace {

uint32_t read32(const uint8_t* p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}

uint32_t adler32(const std::vector<uint8_t>& data) {
    uint32_t a = 1, b = 0;
    for (size_t i = 0; i < data.size();) {
        const size_t end = std::min(i + 5552, data.size());
        for (; i < end; ++i) {
            a += data[i];
            b += a;
        }
        a %= 65521;
        b %= 65521;
    }
    return (b << 16) | a;
}

class LlmFile : public LlmResources {
public:
    Resource resource(const std::string& path) const override {
        const auto it = mEntries.find(path);
        return it == mEntries.end() ? Resource() : it->second;
    }

    bool read(const std::string& path, std::istream& input) {
        uint8_t header[12];
        if (!input.read(reinterpret_cast<char*>(header), sizeof(header))) {
            return false;
        }
        const auto version = read32(header);
        uint32_t headerSize = 20;
        if (version == 3) {
            uint8_t extension[8];
            if (!input.read(reinterpret_cast<char*>(extension), sizeof(extension))) {
                return false;
            }
            headerSize = read32(extension);
            const auto requiredFeatures = read32(extension + 4);
            if (headerSize < 28) {
                return false;
            }
            if (requiredFeatures != 0) {
                MNN_ERROR("Unsupported .mpack required_features: 0x%08x\n", requiredFeatures);
                return false;
            }
        } else if (version != 2) {
            return false;
        }
        const auto size = read32(header + 4), checksum = read32(header + 8);
        constexpr uint32_t limit = 64 * 1024 * 1024;
        if (size < 4 || size > limit) {
            return false;
        }
        FileLoader directory(FileLoader::fileRegion(path, headerSize, size).c_str(), true);
        if (!directory.valid()) {
            return false;
        }
        mDirectory.resize(size);
        if (!directory.read(reinterpret_cast<char*>(mDirectory.data()), size)) {
            return false;
        }
        return checksum == adler32(mDirectory) && readEntries(path, uint64_t(headerSize) + size);
    }

private:
    bool readEntries(const std::string& path, uint64_t fileEnd) {
        const uint32_t count = read32(mDirectory.data());
        if (count == 0 || count > 1024) {
            return false;
        }
        size_t pos = 4;
        for (uint32_t i = 0; i < count; ++i) {
            if (mDirectory.size() - pos < 16) {
                return false;
            }
            const auto p = mDirectory.data() + pos;
            const uint32_t nameSize = read32(p), storage = read32(p + 4);
            Resource r;
            r.size = read32(p + 8) | (uint64_t(read32(p + 12)) << 32);
            pos += 16;
            if (!nameSize || nameSize > mDirectory.size() - pos || !r.size) {
                return false;
            }
            std::string name(reinterpret_cast<const char*>(mDirectory.data() + pos), nameSize);
            pos += nameSize;
            if (LlmConfig::relativeResourcePath("", name) != name) {
                return false;
            }
            if (storage == 0) {
                pos = (pos + 7) & ~size_t(7);
                if (pos > mDirectory.size() || r.size > mDirectory.size() - pos) {
                    return false;
                }
                r.data = mDirectory.data() + pos;
                pos += size_t(r.size);
            } else if (storage == 1) {
                r.path = path;
                r.offset = (fileEnd + 16383) & ~uint64_t(16383);
                r.bounded = true;
                if (!r.valid()) {
                    return false;
                }
                fileEnd = r.offset + r.size;
            } else {
                return false;
            }
            if (!mEntries.emplace(std::move(name), std::move(r)).second) {
                return false;
            }
        }
        // FileLoader checks the last byte with 64-bit offsets on 32-bit Android as well.
        return pos == mDirectory.size() &&
               FileLoader(FileLoader::fileRegion(path, int64_t(fileEnd - 1), 1).c_str(), true).valid();
    }

    std::vector<uint8_t> mDirectory;
    std::unordered_map<std::string, Resource> mEntries;
};

#ifdef MNN_EXPERT_STREAMING
int64_t resolveDefaultBudgetBytes() {
    int64_t budget = 1LL << 30;
#if defined(__APPLE__) && TARGET_OS_IPHONE
    if (__builtin_available(iOS 13.0, *)) {
        // Keep anonymous Arena footprint compact on memory-constrained iPhones so iOS VM
        // compression does not thrash slots or evict the OS page cache used during decode.
        const size_t avail = os_proc_available_memory();
        if (avail > 0 && avail < (4608ULL << 20)) {
            budget = 768LL << 20;
        }
    }
#endif
    return budget;
}
#endif

} // namespace

bool tryReadLlmPackage(const std::string& path, std::shared_ptr<LlmResources>& result) {
    std::ifstream input(path, std::ios::binary);
    uint8_t signature[8];
    if (!input.read(reinterpret_cast<char*>(signature), sizeof(signature)) ||
        read32(signature) != 430 || read32(signature + 4) != 1) {
        return false;
    }
    auto file = std::make_shared<LlmFile>();
    if (file->read(path, input)) {
        result = std::move(file);
    }
    return true;
}

#ifdef MNN_EXPERT_STREAMING
std::unique_ptr<WeightStreamingPolicy> LlmConfig::openWeightStreaming(
    ExpertOffloadLoader& loader, const Express::Executor::RuntimeManager& manager) const {
    const auto modelPath = llm_model();
    const auto weightPath = llm_weight();
    const auto graph = resource(modelPath);
    const auto source = resource(weightPath);
    // A memory-only source, or one bound into the same physical file as
    // the graph, cannot satisfy independently removable source weights.
    struct stat graphStat {}, sourceStat {};
    const bool sameFile = !graph.path.empty() && !source.path.empty() &&
        (graph.path == source.path || (::stat(graph.path.c_str(), &graphStat) == 0 &&
         ::stat(source.path.c_str(), &sourceStat) == 0 && graphStat.st_dev == sourceStat.st_dev &&
         graphStat.st_ino == sourceStat.st_ino));
    if (!source.valid() || source.data || sameFile) {
        return nullptr;
    }
    ExpertOffloadLoader::OffloadSpec spec;
    if (!graph.data) {
        spec.artifactPath = graph.path;
        if (graph.bounded) {
            spec.artifactPath += "." + std::to_string(graph.offset) + "." + std::to_string(graph.size);
        }
    } else if (!base_dir_.empty()) {
        spec.artifactPath = modelPath;
    } else {
        return nullptr;
    }
    spec.artifactPath += ".expert-offload";
    AutoStorage<uint8_t> graphStorage;
    spec.graphBytes = graph.data;
    spec.graphSize = size_t(graph.size);
    if (!spec.graphBytes) {
        FileLoader graphFile(graph.filePath().c_str(), true);
        if (!graphFile.read() || !graphFile.merge(graphStorage)) {
            return nullptr;
        }
        spec.graphBytes = graphStorage.get();
        spec.graphSize = graphStorage.size();
    }
    const auto tie = tie_embeddings_info();
    if (tie.valid && tie.weight_offset != 0) {
        if (tie.weight_offset < 0 || tie.alpha_offset < tie.weight_offset || tie.alpha_size < 0 ||
            tie.alpha_size > INT64_MAX - tie.alpha_offset) {
            return nullptr;
        }
        spec.extraRawOffset = uint64_t(tie.weight_offset);
        spec.extraRawSize = uint64_t(tie.alpha_offset + tie.alpha_size - tie.weight_offset);
    }
    spec.sourcePath = source.path;
    spec.sourceOffset = source.bounded ? source.offset : 0;
    spec.sourceLength = source.bounded ? source.size : 0;
    spec.sourceFilePath = source.filePath();
    const int64_t budgetMb = config_.value("expert_offload_budget_mb", int64_t(0));
    if (budgetMb < 0 || budgetMb > (INT64_MAX >> 20)) {
        return nullptr;
    }
    spec.config.budgetBytes = budgetMb > 0 ? (budgetMb << 20) : resolveDefaultBudgetBytes();
    spec.config.ioThreads = config_.value("expert_io_threads", spec.config.ioThreads);
    spec.config.prefetchTopK = config_.value("expert_prefetch_top_k", spec.config.prefetchTopK);
    spec.config.prefetchMinLayer = config_.value("expert_prefetch_min_layer", spec.config.prefetchMinLayer);
    ErrorCode error = NO_ERROR;
    const auto* runtime = manager.getInside();
    auto policy = loader.open(spec, runtime->mRuntime, runtime->mContent->mConfig, error);
    if (!policy) {
        MNN_ERROR("Expert offload open failed (%d)\n", int(error));
    }
    return policy;
}
#endif

std::string LlmConfig::weightMmapPath(bool talker) const {
    auto path = tmp_path();
    if (path.empty() || !has_talker() || !is_visual()) {
        return path;
    }
    // The two executors number their weight files independently. Neither can
    // trust the old shared directory, even if it has a completed sync marker.
    path = MNNFilePathConcat(path, talker ? "talker" : "thinker");
    if (!MNNCreateDir(path.c_str())) {
        MNN_ERROR("Cannot create weight mmap directory '%s'\n", path.c_str());
        return {};
    }
    return path;
}

Express::Module* LlmConfig::loadModule(const std::vector<std::string>& inputs, const std::vector<std::string>& outputs,
                                       const std::string& path,
                                       const std::shared_ptr<Express::Executor::RuntimeManager>& runtimeManager,
                                       const Express::Module::Config* config, const std::string& weight,
                                       std::shared_ptr<const ModuleContext> context) const {
    const auto graph = resource(path);
    if (!graph.valid()) {
        MNN_ERROR("Missing model resource: %s\n", path.c_str());
        return nullptr;
    }
    std::string externalFile;
#ifdef MNN_EXPERT_STREAMING
    if (auto* experts = context ? context->get<WeightStreamingPolicy>() : nullptr) {
        externalFile = experts->externalLocator();
    }
#endif
    if (externalFile.empty() && (!weight.empty() || resources_)) {
        const auto weights = resource(weight.empty() ? path + ".weight" : weight);
        if (weights.data || (!weight.empty() && !weights.valid())) {
            MNN_ERROR("External weights require a file region: %s\n", path.c_str());
            return nullptr;
        }
        if (weights.bounded) {
            externalFile = FileLoader::fileRegion(weights.path, int64_t(weights.offset), int64_t(weights.size));
            if (externalFile.empty() || !FileLoader(externalFile.c_str(), true).valid()) {
                return nullptr;
            }
        } else {
            externalFile = weights.path;
        }
    }
    const auto load = runtimeManager->getInside()->loadModule;
    if (graph.data) {
        return load(inputs, outputs, {graph.data, size_t(graph.size), externalFile.c_str()}, runtimeManager, config, std::move(context));
    }
    const auto file = graph.filePath();
    if (file.empty() || (graph.bounded && graph.size > INT_MAX)) {
        return nullptr;
    }
    return load(inputs, outputs, {file.c_str(), externalFile.c_str()}, runtimeManager, config, std::move(context));
}

std::map<std::string, Express::VARP> LlmConfig::loadVariables(const std::string& path) const {
    const auto source = resource(path);
    if (!source.valid()) {
        return {};
    }
    return source.data ? Express::Variable::loadMap(source.data, size_t(source.size))
                       : Express::Variable::loadMap(source.filePath().c_str());
}

} // namespace Transformer
} // namespace MNN
