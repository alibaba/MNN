//
//  Schedule.hpp
//  MNN
//
//  Created by MNN on 2018/07/30.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#ifndef Schedule_hpp
#define Schedule_hpp

#include <stdio.h>
#include <MNN/Interpreter.hpp>
#include <map>
#include <string>
#include <vector>
#include <array>
#include "core/Backend.hpp"
#include "core/Command.hpp"
namespace MNN {

struct Op;
struct Net;

/** net scheduler */
class MNN_PUBLIC Schedule {
public:
    enum Type {
        // Size can be compute separately
        SEPARATE = 0,
        // When size is fixed, the content is fixed
        CONSTANT = 1,
        // Size can't be compute separately
        NOT_SEPERATE
    };
    class OpResizeCache {
    public:
        bool match(const std::vector<Tensor*>& inputs, bool& compared);
        void insert(const std::vector<Tensor*>& inputs);
        void close(bool pass = false);
        void open();
        bool needComputeShape = true;
        bool needExecuteConst = false;
        void addContentIndex(int index);
        void copyImmutable(const OpResizeCache& cache);
        bool canCache() const {
            return mCanCache;
        }
    private:
        struct ShapeInfo {
            int order;
            std::vector<int> dim;
            halide_type_t type;
            std::vector<uint8_t> buffer;
        };
        std::vector<ShapeInfo> mInputInfos;
        bool mComputed = false;
        bool mCanCache = false;
        bool mPass = false;
        std::vector<int> mNeedCompareContent;
    };
    /** Per-op scheduling and execution state. */
    struct OpCacheInfo {
        /** op */
        const Op* op;
        /** input tensors */
        std::vector<Tensor*> inputs;
        /** output tensors */
        std::vector<Tensor*> outputs;
        /** schedule type*/
        Schedule::Type type = Schedule::Type::SEPARATE;

        /**Command buffer for cache*/
        CommandBuffer cacheBuffer;

        /**Command buffer for execute*/
        CommandBuffer executeBuffer;

        std::map<const Op*, std::shared_ptr<Execution>> executionCache;
        OpResizeCache computeCache;
        /** True when preRearrangeWeights stripped inline parameters from op. */
        bool strippedInlineParams = false;

        /** For CONSTANT info, can release indexes after resize*/
        std::vector<int> releaseAbleInputs;
    };

    // Backend, Tensor, shape-dirty, content-dirty
    typedef std::tuple<Tensor*, std::shared_ptr<Tensor>, bool, bool> TENSORCACHE;
    struct BackendCache {
        Backend::Info info;
        BackendConfig config;
        std::shared_ptr<Backend> primary;
        std::shared_ptr<Backend> backup;
        bool needComputeShape = true;
        bool needComputeGeometry = true;
        bool reportError = true;
        bool inputBackendChange = false;
        std::map<Tensor*, TENSORCACHE> inputTensorCopyCache;
    };
    struct PipelineInfo {
        BackendCache backend;
        std::vector<OpCacheInfo> ops;
    };

    // Constant tensors keep their original graph indices. Each session fills the
    // remaining slots with its own input, output and intermediate tensors.
    struct SharedConstResource {
        // Release tensors before their allocating backends, then release the runtimes.
        std::shared_ptr<Runtime> defaultRuntime;
        std::shared_ptr<Runtime> constReplaceRuntime;
        std::shared_ptr<Backend> defaultBackend;
        std::shared_ptr<Backend> constReplaceBackend;
        std::vector<std::shared_ptr<Tensor>> allTensors;
    };

    /** schedule info */
    struct ScheduleInfo {
        /** pipelines with backend info */
        std::vector<PipelineInfo> pipelines;
        /** input tensors map */
        std::map<std::string, Tensor*> inputTensors;
        /** output tensors map */
        std::map<std::string, Tensor*> outputTensor;
        /** Default and replace Runtimes for const backends (outlive allTensors and backends) */
        std::shared_ptr<Runtime> defaultRuntime;
        std::shared_ptr<Runtime> constReplaceRuntime;
        /** all tensors */
        std::vector<std::shared_ptr<Tensor>> allTensors;
        /** input valid for resize*/
        bool validForResize;
        /** Default Backend for alloc const*/
        std::shared_ptr<Backend> defaultBackend;
        /** Replace Backend for alloc const*/
        std::shared_ptr<Backend> constReplaceBackend;
        /** size need input's content*/
        bool needInputContentForShape = false;
        /** external weight*/
        std::string externalWeightPath;
    };

    /**
     * @breif schedule net ops to pipeline with configuration.
     * @param net       given net.
     * @param config    given configuration.
     * @return schedule info.
     */
    static bool schedule(ScheduleInfo& result, const Net* net, const std::vector<ScheduleConfig>& config, const RuntimeInfo& runtimeInfo);
    static MNNForwardType getAppropriateType(const ScheduleConfig& config);
};
} // namespace MNN

#endif /* Schedule_hpp */
