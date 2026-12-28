#ifndef RuntimeAttr_hpp
#define RuntimeAttr_hpp
#include <MNN/expr/Executor.hpp>
#include <MNN/expr/Module.hpp>
#include "core/Session.hpp"
namespace MNN{
namespace Express {
// Borrowed from a loaded network. Clones share the same model context.
MNN_PUBLIC const ModuleContext* moduleContext(const std::shared_ptr<Module>& module);

struct Cache {
    AutoStorage<uint8_t> modelBuffer;
    AutoStorage<uint8_t> cacheBuffer;
    size_t cacheOffset = 0;
    std::string cacheFile;
    size_t lastCacheSize = 0;
};
struct RuntimeAttr {
    struct Immutable {
        Session::ModeGroup modes;
        BackendConfig mConfig;
        bool mUserConfig;
        int mNumberThread;
        std::string mExternalFile;
        std::string mNpuDir;
    };
    std::shared_ptr<Immutable> mContent;
    RuntimeInfo mRuntime;
    std::shared_ptr<Runtime> mInfo;
    std::shared_ptr<Cache> mCache;
    // Use for static module to compute flops
    float mFlops;
    mutable int mResizeStatus = 0;

    struct Source {
        Source(const uint8_t* buffer, size_t size, const char* weights = nullptr)
            : data(buffer), length(size), externalFile(weights) {}
        Source(const char* path, const char* weights = nullptr) : file(path), externalFile(weights) {}
        const char* file = nullptr;
        const uint8_t* data = nullptr;
        size_t length = 0;
        // Borrowed for this synchronous load. Null inherits the public runtime setting.
        const char* externalFile = nullptr;
    };

    // Internal entry across the Express/LLM library boundary. Keep the public
    // Module::load signatures and Module::Config layout unchanged.
    static Module* load(const std::vector<std::string>& inputs, const std::vector<std::string>& outputs,
                        Source source, const std::shared_ptr<Executor::RuntimeManager>& runtime,
                        const Module::Config* config, std::shared_ptr<const ModuleContext> context = nullptr);
    decltype(&load) loadModule = &load;
};
struct ExecutorAttr {
    std::shared_ptr<Backend> constantBackend;
    MNNForwardType firstType;
    int numThread = 1;
    BackendConfig config;
    std::string externalFile;
};
};
};


#endif
