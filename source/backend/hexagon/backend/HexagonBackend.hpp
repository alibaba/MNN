
// HexagonBackend.hpp
#ifndef HexagonBackend_hpp
#define HexagonBackend_hpp

#include "core/Backend.hpp"
#include "backend/hexagon/htp-ops-lib/include/htp_command.h"
#include "core/BufferAllocator.hpp"

#include "MNN_generated.h"
#include <map>
#include <memory>
#include <vector>
#include <set>
#include <tuple>

namespace MNN {

class HexagonRuntime;
class HexagonCommand;
struct HexagonBuffer;

class HexagonBackend : public Backend {
public:
    HexagonBackend(const Backend::Info& info, const Runtime* runtime);
    virtual ~HexagonBackend();

    virtual Execution* onCreate(const std::vector<Tensor*>& inputs,
                                const std::vector<Tensor*>& outputs,
                                const MNN::Op* op) override;

    virtual void onResizeBegin() override;
    virtual ErrorCode onResizeEnd() override;

    virtual void onExecuteBegin() const override;
    virtual void onExecuteEnd() const override;

    virtual const Runtime* getRuntime() override;

    virtual MemObj* onAcquire(const Tensor* tensor, StorageType storageType) override;
    virtual bool onClearBuffer() override;
    virtual void onCopyBuffer(const Tensor* srcTensor, const Tensor* dstTensor) const override;

    virtual int onSync(Tensor::MapType mtype, bool toCpu, const Tensor* dstTensor) override;
    BufferAllocator* getAllocator(int type = 0) const;
    static uint8_t* getPtr(const MemChunk& chunk);
    static uint8_t* getPtr(const Tensor* tensor);
    static int getBytes(const Tensor* tensor);
    static size_t getElementSize(const Tensor* tensor, int pack);
    static void fp32ToFp16(const float* src, int16_t* dst, size_t size);
    static void fp16ToFp32(const int16_t* src, float* dst, size_t size);
    size_t getElementSize(const Tensor* tensor) const;
    size_t getSize(const Tensor* tensor) const;

    // FD, offset
    static std::pair<int, int> getDevicePtr(const Tensor* tensor);
    static std::pair<int, int> getDevicePtr(const MemChunk& chunk);
    MemChunk allocCommandSlot(int size) const;
    void freeCommandSlot(const MemChunk& chunk) const;
    bool pushCommand(const MemChunk& cmdChunk, int cmdSize, bool needCopy, bool dirty) const;
    bool hasPendingCommand() const;
    int commandSerial() const;
    // Returns false and latches HexagonRuntime::dspFailed() on DSP submission/sync failure.
    bool flushCommand() const;
    // Keyed by (fd, offset, paddedSize, n, c, hw) so recycled slots with different shapes don't alias.
    typedef std::tuple<int, int, int, int, int, int> UploadStagingKey;
    UploadStagingKey stagingKey(const Tensor* tensor) const;
    // Device ranges already flushed before host upload; cleared on dynamic allocator reset.
    mutable std::set<std::tuple<int, int, int>> mPreFlushedHostWrites;
    void markHostInput(const Tensor* tensor) const;
    void markHostInput(const MemChunk& chunk, int size) const;
    // Persistent compact NCHW-fp16 staging (+512B slack each side) shared by stagedNchwUpload and dense-K conv.
    MemChunk ensureUploadStaging(const Tensor* dstTensor, size_t dataBytes) const;
    bool hasUploadStaging(const Tensor* dstTensor) const;
    void markHostOutput(const Tensor* tensor) const;
    void markHostOutput(const MemChunk& chunk, int size) const;
    void markHexagonOutput(const Tensor* tensor) const;
    void markHexagonOutput(int fd, int offset, int size) const;
    bool hasPendingHexagonWrite(const Tensor* tensor) const;

private:
    void markDynamicHostOutput() const;
    // NCHW fp32 host -> pack64 fp16 upload via compact staging + DSP TENSOR_CONVERT.
    bool stagedNchwUpload(const Tensor* srcTensor, const Tensor* dstTensor, int pack, const uint8_t* srcHost) const;
    struct UploadStaging {
        MemChunk raw;
        MemChunk data;
        size_t capacity = 0;
        std::unique_ptr<HexagonCommand> cmd;
    };
    mutable std::map<UploadStagingKey, std::unique_ptr<UploadStaging>> mUploadStaging;
#ifdef MNN_HEXAGON_ASAN
    void asanRegisterDynamicTensor(const Tensor* tensor, size_t requestedSize) const;
    void asanUnregisterDynamicTensor(const Tensor* tensor) const;
    void asanRefreshDynamicTensorGuards() const;
    void asanClearDynamicTensorGuards() const;

    struct AsanDynamicTensorRecord {
        const Tensor* tensor = nullptr;
        size_t requestedSize = 0;
    };
#endif

    const HexagonRuntime* mRuntime;
    std::shared_ptr<BufferAllocator> mDynamicAlloc;
    std::shared_ptr<size_t> mDynamicGeneration;
    std::shared_ptr<BufferAllocator> mSeparateAlloc;
    std::shared_ptr<size_t> mSeparateGeneration;
    bool mAllOpSupport = true;
    int mDynamicPlaceholderFd = 0x3f000000;
    std::vector<std::unique_ptr<HexagonBuffer>> mDynamicPlaceholders;
#ifdef MNN_HEXAGON_ASAN
    mutable std::vector<AsanDynamicTensorRecord> mAsanDynamicTensors;
#endif
};

} // namespace MNN

#endif
