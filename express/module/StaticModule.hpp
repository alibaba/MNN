//
//  StaticModule.hpp
//  MNN
//
//  Created by MNN on 2020/09/10.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#ifndef StaticModule_hpp
#define StaticModule_hpp

#include <MNN/expr/Module.hpp>
#include <MNN/expr/Executor.hpp>
#include "core/Schedule.hpp"
#include "core/Session.hpp"

namespace MNN {
class Session;
class Backend;
struct BufferStorage;
namespace Express {
class StaticModule : public Module {
public:
    StaticModule(std::vector<int> inputs, std::vector<int> outputs, std::vector<std::shared_ptr<BufferStorage>>&& buffer, Schedule::ScheduleInfo&& scheduleInfo, std::shared_ptr<Schedule::SharedConstResource> sharedConst, Session::ModeGroup&& mode, std::shared_ptr<Executor::RuntimeManager> rt, const Module::Config& config,
                 std::shared_ptr<const ModuleContext> context);
    virtual ~ StaticModule();
    virtual std::vector<Express::VARP> onForward(const std::vector<Express::VARP>& inputs) override;
    virtual void onClearCache() override;
    virtual int onOptimize(Interpreter::SessionMode stage) override;
    const Session* getSession() const { return mSession.get(); }

private:
    ErrorCode _resize(const std::vector<Express::VARP>& inputs);
    ErrorCode _execute();
    // Drops the pinned describes of the executions that were just set up again
    void _releasePinnedDescribes();

    StaticModule() = default;
    void resetInputOutputs();

    Module* clone(CloneContext* ctx) const override;
    struct Resource {
        std::vector<int> mInputs;
        std::vector<int> mOutputs;
        int mOutputNumbers;
        Backend::Info mBnInfo;
        BackendConfig mBnConfig;
        // First: outputIndex, Second: outputTensor Index
        std::vector<int> mOutputFromTensor;
        // First: outputIndex, Second: input var index
        std::vector<std::pair<int, int>> mOutputFromInput;
        bool mUseContentInputs = false;
        std::shared_ptr<Schedule::SharedConstResource> mSharedConst;
        Session::ModeGroup mModes;
        std::vector<std::shared_ptr<BufferStorage>> mBuffer;
        std::vector<bool> mInputNeedCPU;
    };
    std::shared_ptr<Session> mSession;
    std::vector<Tensor*> mInputTensors;
    std::vector<std::pair<Tensor*, MNNForwardType>> mPrevInputTensor;
    // content bytes of content-for-shape inputs (see _resize): resize is only
    // forced when one of these actually changes
    std::vector<std::vector<uint8_t>> mContentCache;
    std::vector<Tensor*> mOutputTensors;
    // Old describes of outputs, whose regions are still used by raster executions (see _resize)
    std::vector<std::shared_ptr<Tensor::InsideDescribe::NativeInsideDescribe>> mPinnedOutputDescribes;
    std::shared_ptr<Resource> mResource;
    bool mShapeInferSeperate = false;
    std::vector<MNN::Express::VARP> mOutputVars;
    std::vector<std::shared_ptr<Tensor>> mOutputHostTensors;
    std::shared_ptr<MNN::Express::Executor::RuntimeManager> mRuntimeManager;
};
} // namespace Express
}
#endif
