//
//  LLMInferenceEngineWrapper.m
//  mnn-llm
//  Modified by 游薪渝(揽清) on 2025/7/7.
//  Created by wangzhaode on 2023/12/14.
//

/**
 * LLMInferenceEngineWrapper - A high-level Objective-C wrapper for MNN LLM inference engine
 *
 * This class provides a convenient interface for integrating MNN's Large Language Model
 * inference capabilities into iOS applications. It handles model loading, configuration,
 * text processing, and streaming output with proper memory management and error handling.
 *
 * Key Features:
 * - Asynchronous model loading with completion callbacks
 * - Streaming text generation with real-time output
 * - Configurable inference parameters through JSON
 * - Memory-mapped model loading for efficiency
 * - Chat history management and conversation context
 * - Benchmarking capabilities for performance testing
 *
 * Usage Examples:
 *
 * 1. Basic Model Loading and Inference:
 * ```objc
 * LLMInferenceEngineWrapper *engine = [[LLMInferenceEngineWrapper alloc]
 *     initWithModelPath:@"/path/to/model"
 *     completion:^(BOOL success) {
 *         if (success) {
 *             NSLog(@"Model loaded successfully");
 *         }
 *     }];
 *
 * [engine processInput:@"Hello, how are you?"
 *           withOutput:^(NSString *output) {
 *               NSLog(@"AI Response: %@", output);
 *           }];
 * ```
 *
 * 2. Configuration with Custom Parameters:
 * ```objc
 * NSString *config = @"{\"temperature\":0.7,\"max_tokens\":100}";
 * [engine setConfigWithJSONString:config];
 * ```
 *
 * 3. Chat History Management:
 * ```objc
 * NSArray *chatHistory = @[
 *     @{@"user": @"What is AI?"},
 *     @{@"assistant": @"AI stands for Artificial Intelligence..."}
 * ];
 * [engine addPromptsFromArray:chatHistory];
 * ```
 *
 * Architecture:
 * - Built on top of MNN's C++ LLM inference engine
 * - Uses smart pointers for automatic memory management
 * - Implements custom stream buffer for real-time text output
 * - Supports both bundled and external model loading
 */

#include <iostream>
#include <string>
#include <unistd.h>
#include <sys/stat.h>
#include <filesystem>
#include <functional>
#include <algorithm>
#include <atomic>
#include <mutex>
#include <thread>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <regex>
#include <unordered_set>
#include <map>
#include <initializer_list>
#include <vector>
#include <utility>
#include <sys/stat.h>
#include <unistd.h>
#include <errno.h>
#include <mach/mach.h>
#include <os/proc.h>
// #include "MNN/expr/ExecutorScope.hpp" // Removed - file not found

/// Current physical memory footprint of this task in bytes. phys_footprint is
/// the metric iOS uses for per-app memory limits (includes compressed pages
/// and IOKit mappings), so it matches the Xcode memory gauge, unlike
/// resident_size which undercounts on iOS.
static int64_t CurrentTaskFootprintBytes() {
    task_vm_info_data_t info;
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    kern_return_t kr = task_info(mach_task_self(), TASK_VM_INFO,
                                 reinterpret_cast<task_info_t>(&info), &count);
    if (kr != KERN_SUCCESS) {
        return 0;
    }
    return static_cast<int64_t>(info.phys_footprint);
}

#import <TargetConditionals.h>
#import <Foundation/Foundation.h>
#import <AVFoundation/AVFoundation.h>

#if defined(__has_include)
#if __has_include(<MNN/expr/Expr.hpp>)
#include <MNN/expr/Expr.hpp>
#else
namespace MNN {
namespace Express {
enum DimensionType { NHWC };
struct DummyVariable {
    struct Info { std::vector<int> dim; };
    Info info;
    template<typename T>
    T* writeMap() { return nullptr; }
    template<typename T>
    T* writeMap() const { return nullptr; }
    Info* getInfo() { return &info; }
    const Info* getInfo() const { return &info; }
};
class VARP {
public:
    DummyVariable storage;
    DummyVariable* operator->() { return &storage; }
    const DummyVariable* operator->() const { return &storage; }
    DummyVariable* get() { return &storage; }
    const DummyVariable* get() const { return &storage; }
    void reset() {}
    explicit operator bool() const { return false; }
};
inline VARP _Input(std::initializer_list<int>, DimensionType, int) { return VARP(); }
}
}
template<typename T>
int halide_type_of() { return 0; }
#endif
#endif
#if __has_include(<UIKit/UIKit.h>)
#import <UIKit/UIKit.h>
#elif __has_include(<AppKit/AppKit.h>)
#import <AppKit/AppKit.h>
#define UIImage NSImage
#endif
#import "LLMInferenceEngineWrapper.h"

#if defined(__has_include) && __has_include(<MNN/llm/llm.hpp>)
#include <MNN/llm/llm.hpp>
using namespace MNN::Transformer;
#else
namespace MNN {
namespace Transformer {
struct PromptImagePart;
struct PromptAudioPart;
struct MultimodalPrompt;
class Llm {
 public:
    static Llm* createLLM(const std::string& config_path);
    virtual void set_config(const std::string& config) = 0;
    virtual void load() = 0;
    virtual void response(const std::string& input_str, std::ostream* os = nullptr, const char* end_with = nullptr) = 0;
    virtual void response(const std::vector<std::pair<std::string, std::string>>& history, std::ostream* os = nullptr, const char* end_with = nullptr, int max_new_tokens = 999999) = 0;
    virtual void response(const MultimodalPrompt& prompt, std::ostream* os = nullptr, const char* end_with = nullptr, int max_new_tokens = 999999) = 0;
    virtual void response(const std::vector<int>& tokens, std::ostream* os = nullptr, const char* end_with = nullptr, int max_new_tokens = 999999) = 0;
    virtual void reset() = 0;
    virtual std::string apply_chat_template(const std::vector<std::pair<std::string, std::string>>& history) const = 0;
    virtual std::vector<int> tokenizer_encode(const std::string& prompt) = 0;
    virtual std::vector<int> tokenizer_encode(const MultimodalPrompt& prompt) = 0;
    virtual bool stoped() = 0;
    virtual int generate(int max_token_number = 0) = 0;
    virtual void generateWavform() = 0;
    virtual void setWavformCallback(std::function<bool(const float*, size_t, bool)> callback) = 0;
    struct LlmContext {
        int prompt_len;
        int gen_seq_len;
        int64_t prefill_us;
        int64_t decode_us;
    };
    virtual LlmContext* getContext() = 0;
    virtual ~Llm() = default;
};
struct PromptImagePart {
    MNN::Express::VARP image_data;
    int width = 0;
    int height = 0;
};
struct PromptAudioPart {
    std::string file_path;
    MNN::Express::VARP waveform;
};
struct MultimodalPrompt {
    std::string prompt_template;
    std::map<std::string, PromptImagePart> images;
    std::map<std::string, PromptAudioPart> audios;
};
}
}
using namespace MNN::Transformer;
#endif

using ChatMessage = std::pair<std::string, std::string>;

// MARK: - Benchmark Progress Info Implementation

@implementation BenchmarkProgressInfo

- (instancetype)init {
    self = [super init];
    if (self) {
        _progress = 0;
        _statusMessage = @"";
        _progressType = BenchmarkProgressTypeUnknown;
        _currentIteration = 0;
        _totalIterations = 0;
        _nPrompt = 0;
        _nGenerate = 0;
        _runTimeSeconds = 0.0f;
        _prefillTimeSeconds = 0.0f;
        _decodeTimeSeconds = 0.0f;
        _prefillSpeed = 0.0f;
        _decodeSpeed = 0.0f;
    }
    return self;
}

@end

// MARK: - Benchmark Result Implementation

@implementation BenchmarkResult

- (instancetype)init {
    self = [super init];
    if (self) {
        _success = NO;
        _errorMessage = nil;
        _prefillTimesUs = @[];
        _decodeTimesUs = @[];
        _sampleTimesUs = @[];
        _promptTokens = 0;
        _generateTokens = 0;
        _repeatCount = 0;
        _kvCacheEnabled = NO;
    }
    return self;
}

@end


/**
 * C++ Benchmark result structure
 */
struct BenchmarkResultCpp {
    bool success;
    std::string error_message;
    std::vector<int64_t> prefill_times_us;
    std::vector<int64_t> decode_times_us;
    std::vector<int64_t> sample_times_us;
    int prompt_tokens;
    int generate_tokens;
    int repeat_count;
    bool kv_cache_enabled;
};

/**
 * C++ Benchmark progress info structure 
 */
struct BenchmarkProgressInfoCpp {
    int progress;
    std::string statusMessage;
    int progressType;
    int currentIteration;
    int totalIterations;
    int nPrompt;
    int nGenerate;
    float runTimeSeconds;
    float prefillTimeSeconds;
    float decodeTimeSeconds;
    float prefillSpeed;
    float decodeSpeed;
    
    BenchmarkProgressInfoCpp() : progress(0), statusMessage(""), progressType(0),
                                currentIteration(0), totalIterations(0), nPrompt(0), nGenerate(0),
                                runTimeSeconds(0.0f), prefillTimeSeconds(0.0f), decodeTimeSeconds(0.0f),
                                prefillSpeed(0.0f), decodeSpeed(0.0f) {}
};

// MARK: - C++ Benchmark Implementation

/**
 * C++ Benchmark callback structure 
 */
struct BenchmarkCallback {
    std::function<void(const BenchmarkProgressInfoCpp& progressInfo)> onProgress;
    std::function<void(const std::string& error)> onError;
    std::function<void(const std::string& detailed_stats)> onIterationComplete;
};


/**
 * Enhanced LlmStreamBuffer with improved performance and error handling
 */
class OptimizedLlmStreamBuffer : public std::streambuf {
public:
    using CallBack = std::function<void(const char* str, size_t len)>;
    
    OptimizedLlmStreamBuffer(CallBack callback) : callback_(callback) {
        buffer_.reserve(1024); // Pre-allocate buffer for better performance
    }
    
    ~OptimizedLlmStreamBuffer() {
        flushBuffer();
    }

protected:
    virtual std::streamsize xsputn(const char* s, std::streamsize n) override {
        if (!callback_ || n <= 0) {
            return n;
        }
        
        try {
            buffer_.append(s, n);
            // Forward every complete token fragment immediately. The previous
            // 64-byte batching made the UI's first visible token depend on when
            // the response happened to reach a punctuation mark or the byte
            // threshold, which was especially noticeable for code generation.
            flushBuffer();
            
            return n;
        }
        catch (const std::exception& e) {
            NSLog(@"Error in stream buffer: %s", e.what());
            return -1;
        }
    }

    virtual int sync() override {
        flushBuffer();
        return 0;
    }

private:
    void flushBuffer() {
        if (callback_ && !buffer_.empty()) {
            // A token fragment can end in the middle of a multi-byte UTF-8
            // scalar. Keep an incomplete suffix for the next fragment instead of
            // sending an invalid NSString chunk that the UI silently drops.
            const size_t flushLength = completeUtf8PrefixLength(buffer_);
            if (flushLength == 0) {
                return;
            }
            callback_(buffer_.data(), flushLength);
            buffer_.erase(0, flushLength);
        }
    }

    static size_t completeUtf8PrefixLength(const std::string& text) {
        const size_t length = text.size();
        if (length == 0) {
            return 0;
        }

        size_t sequenceStart = length - 1;
        while (sequenceStart > 0 &&
               (static_cast<unsigned char>(text[sequenceStart]) & 0xC0) == 0x80) {
            --sequenceStart;
        }

        const unsigned char leadingByte = static_cast<unsigned char>(text[sequenceStart]);
        size_t expectedLength = 1;
        if ((leadingByte & 0xE0) == 0xC0) {
            expectedLength = 2;
        } else if ((leadingByte & 0xF0) == 0xE0) {
            expectedLength = 3;
        } else if ((leadingByte & 0xF8) == 0xF0) {
            expectedLength = 4;
        }

        const size_t availableLength = length - sequenceStart;
        return availableLength < expectedLength ? sequenceStart : length;
    }
    
    CallBack callback_ = nullptr;
    std::string buffer_; // Buffer for accumulating output
};

static std::vector<std::string> ExtractImagePlaceholders(const std::string& prompt) {
    std::vector<std::string> keys;
    try {
        std::regex img_regex("<img>([^<]+)</img>");
        auto begin = std::sregex_iterator(prompt.begin(), prompt.end(), img_regex);
        auto end = std::sregex_iterator();
        for (auto it = begin; it != end; ++it) {
            if ((*it).size() > 1) {
                keys.push_back((*it)[1].str());
            }
        }
    } catch (const std::exception& e) {
        NSLog(@"Regex error while extracting image placeholders: %s", e.what());
    }
    return keys;
}

static void RemoveImagePlaceholder(std::string& prompt, const std::string& key) {
    if (key.empty()) { return; }
    const std::string tag = "<img>" + key + "</img>";
    size_t pos = 0;
    while ((pos = prompt.find(tag, pos)) != std::string::npos) {
        prompt.erase(pos, tag.size());
    }
}

static std::vector<std::string> ExtractAudioPlaceholders(const std::string& prompt) {
    std::vector<std::string> keys;
    try {
        std::regex audio_regex("<audio>([^<]+)</audio>");
        auto begin = std::sregex_iterator(prompt.begin(), prompt.end(), audio_regex);
        auto end = std::sregex_iterator();
        for (auto it = begin; it != end; ++it) {
            if ((*it).size() > 1) {
                keys.push_back((*it)[1].str());
            }
        }
    } catch (const std::exception& e) {
        NSLog(@"Regex error while extracting audio placeholders: %s", e.what());
    }
    return keys;
}

static void RemoveAudioPlaceholder(std::string& prompt, const std::string& key) {
    if (key.empty()) { return; }
    const std::string tag = "<audio>" + key + "</audio>";
    size_t pos = 0;
    while ((pos = prompt.find(tag, pos)) != std::string::npos) {
        prompt.erase(pos, tag.size());
    }
}

static std::vector<std::string> ExtractVideoPlaceholders(const std::string& prompt) {
    std::vector<std::string> keys;
    try {
        std::regex video_regex("<video>([^<]+)</video>");
        auto begin = std::sregex_iterator(prompt.begin(), prompt.end(), video_regex);
        auto end = std::sregex_iterator();
        for (auto it = begin; it != end; ++it) {
            if ((*it).size() > 1) {
                keys.push_back((*it)[1].str());
            }
        }
    } catch (const std::exception& e) {
        NSLog(@"Regex error while extracting video placeholders: %s", e.what());
    }
    return keys;
}

static void ReplaceVideoPlaceholder(std::string& prompt, const std::string& key, const std::string& replacement) {
    if (key.empty()) { return; }
    const std::string tag = "<video>" + key + "</video>";
    size_t pos = 0;
    while ((pos = prompt.find(tag, pos)) != std::string::npos) {
        prompt.replace(pos, tag.size(), replacement);
        pos += replacement.size();
    }
}

static UIImage *LoadUIImageFromPath(const std::string& path) {
    NSString *nsPath = [NSString stringWithUTF8String:path.c_str()];
    if (!nsPath || nsPath.length == 0) {
        return nil;
    }
    if (![[NSFileManager defaultManager] fileExistsAtPath:nsPath]) {
        return nil;
    }
#if TARGET_OS_IPHONE
    return [UIImage imageWithContentsOfFile:nsPath];
#else
    return [[NSImage alloc] initWithContentsOfFile:nsPath];
#endif
}

static NSArray<UIImage *> *ExtractFramesFromVideoAtPath(NSString *videoPath, NSInteger maxFrames) {
    if (!videoPath) { return nil; }
    NSURL *url = [NSURL fileURLWithPath:videoPath];
    AVURLAsset *asset = [AVURLAsset assetWithURL:url];
    if (!asset) { return nil; }
    NSError *error = nil;
    if ([asset tracksWithMediaType:AVMediaTypeVideo].count == 0) {
        return nil;
    }
    AVAssetImageGenerator *generator = [AVAssetImageGenerator assetImageGeneratorWithAsset:asset];
    generator.appliesPreferredTrackTransform = YES;
    generator.requestedTimeToleranceAfter = CMTimeMake(1, 30);
    generator.requestedTimeToleranceBefore = CMTimeMake(1, 30);

    CMTime durationTime = asset.duration;
    Float64 duration = CMTimeGetSeconds(durationTime);
    if (!isfinite(duration) || duration <= 0) {
        return nil;
    }

    NSInteger frameCount = MAX(1, MIN(maxFrames, (NSInteger)ceil(duration)));
    NSMutableArray<UIImage *> *frames = [NSMutableArray arrayWithCapacity:frameCount];
    for (NSInteger index = 0; index < frameCount; index++) {
        Float64 seconds = MIN(duration - 0.001, (duration / frameCount) * index);
        CMTime time = CMTimeMakeWithSeconds(seconds, durationTime.timescale == 0 ? 600 : durationTime.timescale);
        CGImageRef cgImage = [generator copyCGImageAtTime:time actualTime:NULL error:&error];
        if (cgImage) {
#if TARGET_OS_IPHONE
            UIImage *image = [UIImage imageWithCGImage:cgImage];
#else
            NSSize size = NSMakeSize(CGImageGetWidth(cgImage), CGImageGetHeight(cgImage));
            UIImage *image = [[NSImage alloc] initWithCGImage:cgImage size:size];
#endif
            [frames addObject:image];
            CGImageRelease(cgImage);
        }
    }
    return frames.count > 0 ? frames : nil;
}

static std::vector<std::string> ExtractVideoFramesToFilePaths(NSString *videoPath, NSInteger maxFrames) {
    std::vector<std::string> filePaths;
    if (!videoPath) {
        return filePaths;
    }
    NSURL *url = [NSURL fileURLWithPath:videoPath];
    AVURLAsset *asset = [AVURLAsset assetWithURL:url];
    if (!asset) {
        return filePaths;
    }
    NSError *error = nil;
    NSArray<AVAssetTrack *> *tracks = [asset tracksWithMediaType:AVMediaTypeVideo];
    if (tracks.count == 0) {
        return filePaths;
    }
    CMTime durationTime = asset.duration;
    Float64 duration = CMTimeGetSeconds(durationTime);
    if (!isfinite(duration) || duration <= 0) {
        return filePaths;
    }
    NSInteger frameCount = MAX(1, MIN(maxFrames, (NSInteger)ceil(duration)));
    AVAssetImageGenerator *generator = [AVAssetImageGenerator assetImageGeneratorWithAsset:asset];
    generator.appliesPreferredTrackTransform = YES;
    generator.requestedTimeToleranceAfter = CMTimeMake(1, 30);
    generator.requestedTimeToleranceBefore = CMTimeMake(1, 30);

    NSString *tempDir = NSTemporaryDirectory();
    NSString *baseName = [[videoPath lastPathComponent] stringByDeletingPathExtension];
    if (baseName.length == 0) {
        baseName = @"video";
    }

    for (NSInteger index = 0; index < frameCount; index++) {
        Float64 seconds = MIN(duration - 0.001, (duration / frameCount) * index);
        CMTime time = CMTimeMakeWithSeconds(seconds, durationTime.timescale == 0 ? 600 : durationTime.timescale);
        CGImageRef cgImage = [generator copyCGImageAtTime:time actualTime:NULL error:&error];
        if (!cgImage) {
            if (error) {
                NSLog(@"[LegacyVideo] Failed to extract frame %ld: %@", (long)index, error.localizedDescription);
            }
            continue;
        }
#if TARGET_OS_IPHONE
        UIImage *image = [UIImage imageWithCGImage:cgImage];
        NSData *data = UIImageJPEGRepresentation(image, 0.9);
#else
        NSBitmapImageRep *rep = [[NSBitmapImageRep alloc] initWithCGImage:cgImage];
        NSData *data = [rep representationUsingType:NSBitmapImageFileTypeJPEG properties:@{NSImageCompressionFactor: @0.9}];
#endif
        CGImageRelease(cgImage);
        if (!data) {
            continue;
        }

        NSString *uuid = [[NSUUID UUID] UUIDString];
        NSString *fileName = [NSString stringWithFormat:@"%@_frame_%ld_%@.jpg", baseName, (long)index, uuid];
        NSString *filePath = [tempDir stringByAppendingPathComponent:fileName];

        if ([data writeToFile:filePath atomically:YES]) {
            filePaths.push_back([filePath UTF8String]);
        } else {
            NSLog(@"[LegacyVideo] Failed to write frame to %@", filePath);
        }
    }
    return filePaths;
}

static std::string ProcessLegacyVideoPlaceholders(const std::string& prompt, int maxFrames) {
    if (prompt.find("<video>") == std::string::npos) {
        return prompt;
    }
    std::string processed = prompt;
    auto videoKeys = ExtractVideoPlaceholders(prompt);
    std::unordered_set<std::string> handled;
    for (const auto& videoPath : videoKeys) {
        if (handled.count(videoPath) > 0) {
            continue;
        }
        handled.insert(videoPath);

        NSString *nsVideoPath = [NSString stringWithUTF8String:videoPath.c_str()];
        if (!nsVideoPath || ![[NSFileManager defaultManager] fileExistsAtPath:nsVideoPath]) {
            NSLog(@"[LegacyVideo] Video file not found for placeholder %@", nsVideoPath ?: @"(null)");
            ReplaceVideoPlaceholder(processed, videoPath, "");
            continue;
        }
        auto framePaths = ExtractVideoFramesToFilePaths(nsVideoPath, maxFrames);
        if (framePaths.empty()) {
            NSLog(@"[LegacyVideo] No frames extracted for %@", nsVideoPath);
            ReplaceVideoPlaceholder(processed, videoPath, "");
            continue;
        }

        std::string replacement;
        for (const auto& framePath : framePaths) {
            replacement += "<img>" + framePath + "</img>";
        }
        NSLog(@"[LegacyVideo] Replaced %@ with %lu frame placeholders", nsVideoPath, (unsigned long)framePaths.size());
        ReplaceVideoPlaceholder(processed, videoPath, replacement);
    }
    return processed;
}

@interface LLMInferenceEngineWrapper ()
- (MNN::Express::VARP)convertUIImageToVARP:(UIImage *)image;
@end

enum class GenerationLimit { None, Output, Context };

@implementation LLMInferenceEngineWrapper {
    std::shared_ptr<MNN::Transformer::Llm> _llm;
    std::vector<ChatMessage> _history;
    std::mutex _historyMutex;
    bool _conversationContextEnabled;
    std::atomic<int> _contextTokenLimit;
    std::atomic<int> _contextInputTokens;
    std::atomic<int> _contextGeneratedTokens;
    std::atomic<GenerationLimit> _generationLimit;
    std::atomic<int> _cachedTokens;
    std::atomic<int> _workspaceTokens;
    std::atomic<int64_t> _modelBaselineBytes;
    std::atomic<int> _memorySampleID;
    std::atomic<int64_t> _memorySamplePeakBytes;
    std::atomic<int> _memorySampleInputTokens;
    std::atomic<int> _memorySampleCacheTokens;
    int _kvKeyBytes;
    int _kvValueBytes;
    int _kvScaleBytes;
    int _activationBytes;
    BOOL _metalBackend;
    std::atomic<bool> _isProcessing;
    std::atomic<bool> _isBenchmarkRunning;
    std::atomic<bool> _shouldStopBenchmark;
    std::atomic<bool> _shouldStopInference;
    std::atomic<int> _videoMaxFrames;
    int _maxNewTokens;
    std::atomic<bool> _enableAudioOutput;
    NSString *_talkerSpeaker;
    BOOL (^_audioWaveformCallback)(const float *, size_t, BOOL);
    NSString *_modelPath;
}

#if DEBUG
+ (void)runNativeProbe {
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        @autoreleasepool {
            NSString *modelPath = [[NSBundle mainBundle] pathForResource:@"slm270M" ofType:nil inDirectory:@"LocalModel"];
            if (!modelPath) {
                NSLog(@"[NativeProbe] bundled model is missing");
                return;
            }
            std::string configPath = std::string([[modelPath stringByAppendingPathComponent:@"config.json"] UTF8String]);
            std::unique_ptr<MNN::Transformer::Llm> llm(MNN::Transformer::Llm::createLLM(configPath));
            if (!llm) {
                NSLog(@"[NativeProbe] createLLM failed");
                return;
            }
            NSString *tempPath = [NSTemporaryDirectory() stringByAppendingPathComponent:@"MNN_native_probe_temp"];
            [[NSFileManager defaultManager] removeItemAtPath:tempPath error:nil];
            [[NSFileManager defaultManager] createDirectoryAtPath:tempPath
                                      withIntermediateDirectories:YES attributes:nil error:nil];
            std::string config = "{\"tmp_path\":\"" + std::string([tempPath UTF8String]) +
                                 "\",\"use_mmap\":false}";
            llm->set_config(config);
            llm->load();

            for (int run = 1; run <= 2; ++run) {
                llm->reset();
                std::ostringstream answer;
                std::vector<ChatMessage> prompt{{"user", "介绍一下你自己"}};
                llm->response(prompt, &answer, "", 256);
                NSString *response = [NSString stringWithUTF8String:answer.str().c_str()] ?: @"<invalid UTF-8>";
                NSLog(@"[NativeProbe] run=%d tokens=%d stopped=%@ response=%@", run,
                      llm->getContext()->gen_seq_len, llm->stoped() ? @"YES" : @"NO", response);
            }
        }
    });
}
#endif

/**
 * Initializes the LLM inference engine with a model path
 *
 * This method asynchronously loads the LLM model from the specified path
 * and calls the completion handler on the main queue when finished.
 *
 * @param modelPath The file system path to the model directory
 * @param completion Completion handler called with success/failure status
 * @return Initialized instance of LLMInferenceEngineWrapper
 */
- (instancetype)initWithModelPath:(NSString *)modelPath completion:(CompletionHandler)completion {
    self = [super init];
    if (self) {
        _modelPath = [modelPath copy];
        _isProcessing = false;
        _isBenchmarkRunning = false;
        _conversationContextEnabled = false;
        _contextTokenLimit = 0;
        _contextInputTokens = 0;
        _contextGeneratedTokens = 0;
        _generationLimit = GenerationLimit::None;
        _cachedTokens = 0;
        _workspaceTokens = 0;
        _modelBaselineBytes = 0;
        _memorySampleID = 0;
        _memorySamplePeakBytes = 0;
        _memorySampleInputTokens = 0;
        _memorySampleCacheTokens = 0;
        _kvKeyBytes = _kvValueBytes = _activationBytes = 2;
        _kvScaleBytes = 0;
        _metalBackend = YES;
        _shouldStopBenchmark = false;
        _shouldStopInference = false;
        _videoMaxFrames = 8;
        _enableAudioOutput = false;
        _talkerSpeaker = @"default";
        _audioWaveformCallback = nil;
        
        dispatch_async(dispatch_get_global_queue(DISPATCH_QUEUE_PRIORITY_HIGH, 0), ^{
            // Resolve the model path using the new path resolution logic
            NSString *resolvedPath = [self resolveModelPath:modelPath];
            BOOL success = [self loadModelFromPath:resolvedPath];
            
            dispatch_async(dispatch_get_main_queue(), ^{
                if (completion) {
                    completion(success);
                }
            });
        });
    }
    return self;
}

/**
 * Utility function to remove a directory and all its contents
 *
 * @param path The directory path to remove
 * @return true if successful, false otherwise
 */
bool removeDirectorySafely(const std::string& path) {
    @try {
        NSString *pathStr = [NSString stringWithUTF8String:path.c_str()];
        NSFileManager *fileManager = [NSFileManager defaultManager];
        
        if ([fileManager fileExistsAtPath:pathStr]) {
            NSError *error = nil;
            BOOL success = [fileManager removeItemAtPath:pathStr error:&error];
            if (!success && error) {
                NSLog(@"Error removing directory %s: %@", path.c_str(), error.localizedDescription);
                return false;
            }
            return success;
        }
        return true;
    } @catch (NSException *exception) {
        NSLog(@"Exception removing directory %s: %@", path.c_str(), exception.reason);
        return false;
    }
}

/**
 * Resolves model path for new ModelIndex.json structure
 *
 * @param modelPath The original model path from ModelInfo
 * @return Resolved absolute path to the model directory
 */
- (NSString *)resolveModelPath:(NSString *)modelPath {
    // Check if this is a new ModelIndex.json structure path
    if ([modelPath hasPrefix:@"LocalModel/"]) {
        NSString *bundlePath = [[NSBundle mainBundle] resourcePath];
        return [bundlePath stringByAppendingPathComponent:modelPath];
    }
    
    // Check if this is a bundle_root path (legacy flattened structure)
    if ([modelPath hasPrefix:@"bundle_root/"]) {
        NSString *bundlePath = [[NSBundle mainBundle] resourcePath];
        return bundlePath;
    }
    
    // For absolute paths or other formats, return as-is
    return modelPath;
}

/**
 * Validates model path and configuration
 *
 * @param modelPath The path to validate
 * @return YES if path is valid and contains required files
 */
- (BOOL)validateModelPath:(NSString *)modelPath {
    if (!modelPath || modelPath.length == 0) {
        NSLog(@"Error: Model path is nil or empty");
        return NO;
    }
    
    NSFileManager *fileManager = [NSFileManager defaultManager];
    BOOL isDirectory;
    
    if (![fileManager fileExistsAtPath:modelPath isDirectory:&isDirectory] || !isDirectory) {
        NSLog(@"Error: Model path does not exist or is not a directory: %@", modelPath);
        return NO;
    }
    
    NSString *configPath = [modelPath stringByAppendingPathComponent:@"config.json"];
    if (![fileManager fileExistsAtPath:configPath]) {
        NSLog(@"Error: config.json not found at path: %@", configPath);
        return NO;
    }
    
    return YES;
}

/**
 * Loads the LLM model from the application bundle
 *
 * This method is used for testing with models bundled within the app.
 * It sets up the model with default configuration and temporary directory.
 *
 * @return YES if model loading succeeds, NO otherwise
 */
- (BOOL)loadModel {
    @try {
        _maxNewTokens = 999999;
        if (_llm) {
            NSLog(@"Warning: Model already loaded");
            return YES;
        }
        
        NSString *bundleDirectory = [[NSBundle mainBundle] bundlePath];
        std::string model_dir = [bundleDirectory UTF8String];
        std::string config_path = model_dir + "/config.json";
        
        _llm.reset(MNN::Transformer::Llm::createLLM(config_path));
        if (!_llm) {
            NSLog(@"Error: Failed to create LLM from bundle");
            return NO;
        }
        
        NSString *tempDirectory = NSTemporaryDirectory();
        std::string configStr = "{\"tmp_path\":\"" + std::string([tempDirectory UTF8String]) + "\", \"use_mmap\":true}";
        _llm->set_config(configStr);
        if (!_llm->load()) {
            NSLog(@"Error: LLM engine failed to load model from bundle");
            _llm.reset();
            return NO;
        }

        
        NSLog(@"Model loaded successfully from bundle");
        return YES;
    }
    @catch (NSException *exception) {
        NSLog(@"Exception during model loading: %@", exception.reason);
        _llm.reset();
        return NO;
    }
}

/**
 * Loads the LLM model from a specified file system path
 *
 * This method handles the complete model loading process including:
 * - Path validation and error checking
 * - Reading model configuration from config.json
 * - Setting up temporary directories for model operations
 * - Configuring memory mapping settings
 * - Loading the model into memory with proper error handling
 *
 * @param modelPath The file system path to the model directory
 * @return YES if model loading succeeds, NO otherwise
 */
- (BOOL)loadModelFromPath:(NSString *)modelPath {
    @try {
        if (_llm) {
            NSLog(@"Warning: Model already loaded");
            return YES;
        }
        
        if (![self validateModelPath:modelPath]) {
            return NO;
        }
        
        std::string config_path = std::string([modelPath UTF8String]) + "/config.json";
        
        // Read and parse configuration with error handling
        NSError *error = nil;
        NSData *configData = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:config_path.c_str()]];
        if (!configData) {
            NSLog(@"Error: Failed to read config file at %s", config_path.c_str());
            return NO;
        }
        
        NSDictionary *configDict = [NSJSONSerialization JSONObjectWithData:configData options:0 error:&error];
        if (error || ![configDict isKindOfClass:[NSDictionary class]]) {
            NSLog(@"Error parsing config JSON: %@", error.localizedDescription);
            return NO;
        }

        // Merge the writable settings created by the gear UI before loading
        // the model. Backend, precision, thread count, and mmap are load-time
        // settings; applying them after _llm->load() cannot recreate runtime.
        NSMutableDictionary *mergedConfig = [configDict mutableCopy];
        if (!mergedConfig[@"backend_type"]) mergedConfig[@"backend_type"] = @"metal";
        NSString *documentsPath = [NSSearchPathForDirectoriesInDomains(
            NSDocumentDirectory, NSUserDomainMask, YES) firstObject];
        NSString *modelName = [modelPath lastPathComponent];
        NSString *customConfigPath = [[documentsPath stringByAppendingPathComponent:@"MNNConfigs"]
            stringByAppendingPathComponent:modelName];
        customConfigPath = [customConfigPath stringByAppendingPathComponent:@"custom_config.json"];

        NSData *customConfigData = [NSData dataWithContentsOfFile:customConfigPath];
        if (customConfigData) {
            NSError *customError = nil;
            NSDictionary *customConfig = [NSJSONSerialization JSONObjectWithData:customConfigData
                                                                           options:0
                                                                             error:&customError];
            if (!customError && [customConfig isKindOfClass:[NSDictionary class]]) {
                [mergedConfig addEntriesFromDictionary:customConfig];

                // Promote legacy gear keys when a bundled config already has
                // the canonical spelling, which otherwise takes precedence.
                NSDictionary<NSString *, NSString *> *legacyKeyMap = @{
                    @"topK": @"top_k",
                    @"topP": @"top_p",
                    @"minP": @"min_p",
                    @"tfsZ": @"tfs_z",
                    @"penalty": @"repetition_penalty",
                    @"nGram": @"n_gram",
                    @"nGramFactor": @"ngram_factor",
                };
                for (NSString *legacyKey in legacyKeyMap) {
                    NSString *canonicalKey = legacyKeyMap[legacyKey];
                    if (customConfig[canonicalKey] == nil && customConfig[legacyKey] != nil) {
                        mergedConfig[canonicalKey] = customConfig[legacyKey];
                    }
                }
            } else {
                NSLog(@"Warning: Ignoring invalid custom config at %@: %@",
                      customConfigPath, customError.localizedDescription);
            }
        }
        
        // Get memory mapping setting with default fallback
        BOOL useMmap = mergedConfig[@"use_mmap"] == nil ? YES : [mergedConfig[@"use_mmap"] boolValue];
        int configuredMaxNewTokens = mergedConfig[@"max_new_tokens"] ? [mergedConfig[@"max_new_tokens"] intValue] : 128;
        _maxNewTokens = std::max(1, std::min(4096, configuredMaxNewTokens));
        
        // Create LLM instance with error checking
        _llm.reset(MNN::Transformer::Llm::createLLM(config_path));
        if (!_llm) {
            NSLog(@"Error: Failed to create LLM instance from config: %s", config_path.c_str());
            return NO;
        }
        
        // Setup temporary directory with improved error handling
        // Use iOS system temporary directory instead of model path (which is read-only in Bundle)
        NSString *tempDir = NSTemporaryDirectory();
        NSString *tempModelName = [[modelPath lastPathComponent] stringByDeletingPathExtension];
        NSString *tempDirPath = [tempDir stringByAppendingPathComponent:[NSString stringWithFormat:@"MNN_%@_temp", tempModelName]];
        std::string temp_directory_path = [tempDirPath UTF8String];
        
        // Clean up existing temp directory
        if (!removeDirectorySafely(temp_directory_path)) {
            NSLog(@"Warning: Failed to remove existing temp directory, continuing...");
        }
        
        // Create new temp directory in system temp location
        if (mkdir(temp_directory_path.c_str(), 0755) != 0 && errno != EEXIST) {
            NSLog(@"Error: Failed to create temp directory: %s, errno: %d", temp_directory_path.c_str(), errno);
            _llm.reset();
            return NO;
        }
        
        NSLog(@"Created temp directory at: %s", temp_directory_path.c_str());
        
        // Configure LLM with proper error handling
        bool useMmapCpp = (useMmap == YES);
        std::string configStr = "{\"tmp_path\":\"" + temp_directory_path + "\", \"use_mmap\":" + (useMmapCpp ? "true" : "false") + "}";
        
        _llm->set_config(configStr);

        NSData *mergedConfigData = [NSJSONSerialization dataWithJSONObject:mergedConfig options:0 error:&error];
        if (!mergedConfigData || error) {
            NSLog(@"Error serializing merged model config: %@", error.localizedDescription);
            _llm.reset();
            return NO;
        }
        NSString *mergedConfigString = [[NSString alloc] initWithData:mergedConfigData encoding:NSUTF8StringEncoding];
        _llm->set_config(std::string([mergedConfigString UTF8String]));
        // fprintf(stderr) on purpose: NSLog arguments show up as <private> in
        // device syslogs, which hides the very settings we need to verify.
        fprintf(stderr, "Loading model with backend=%s, precision=%s, threads=%s, use_mmap=%s\n",
                [[NSString stringWithFormat:@"%@", mergedConfig[@"backend_type"] ?: @"cpu"] UTF8String],
                [[NSString stringWithFormat:@"%@", mergedConfig[@"precision"] ?: @"low"] UTF8String],
                [[NSString stringWithFormat:@"%@", mergedConfig[@"thread_num"] ?: @4] UTF8String],
                useMmap ? "true" : "false");
        NSLog(@"Loading model with backend=%@, precision=%@, threads=%@, use_mmap=%@",
              mergedConfig[@"backend_type"] ?: @"cpu",
              mergedConfig[@"precision"] ?: @"low",
              mergedConfig[@"thread_num"] ?: @4,
              useMmap ? @"true" : @"false");
        if (!_llm->load()) {
            NSLog(@"Error: LLM engine failed to load model at %@", modelPath);
            _llm.reset();
            return NO;
        }
        _metalBackend = [mergedConfig[@"backend_type"] isEqual:@"metal"];
        // Metal stores float tensors as half except in high precision. Use FP32
        // as a conservative estimate for other backends with different packing.
        _activationBytes = _metalBackend && ![mergedConfig[@"precision"] isEqual:@"high"] ? 2 : 4;
        int attentionMode = [mergedConfig[@"attention_mode"] ?: mergedConfig[@"quant_qkv"] ?: @8 intValue];
        _kvKeyBytes = _metalBackend && attentionMode % 8 >= 1 ? 1 : _activationBytes;
        _kvValueBytes = _metalBackend && attentionMode % 8 > 1 ? 1 : _activationBytes;
        _kvScaleBytes = _metalBackend && attentionMode % 8 >= 1 ? 4 * _activationBytes : 0;
        _modelBaselineBytes.store(CurrentTaskFootprintBytes());
        
        NSLog(@"Model loaded successfully from path: %@", modelPath);
        return YES;
    }
    @catch (NSException *exception) {
        NSLog(@"Exception during model loading: %@", exception.reason);
        _llm.reset();
        return NO;
    }
}

/**
 * Sets the configuration for the LLM engine using a JSON string
 *
 * This method allows runtime configuration of various LLM parameters
 * such as temperature, max tokens, sampling methods, etc.
 *
 * @param jsonStr JSON string containing configuration parameters
 */
- (void)setConfigWithJSONString:(NSString *)jsonStr {
    if (!_llm) {
        NSLog(@"Error: LLM not initialized, cannot set configuration");
        return;
    }
    
    if (!jsonStr || jsonStr.length == 0) {
        NSLog(@"Error: JSON string is nil or empty");
        return;
    }
    
    @try {
        NSLog(@"[AudioWrapper] setConfigWithJSONString length=%lu content=%@", (unsigned long)[jsonStr length], jsonStr);
        // Validate JSON format
        NSError *error = nil;
        NSData *jsonData = [jsonStr dataUsingEncoding:NSUTF8StringEncoding];
        NSDictionary *config = [NSJSONSerialization JSONObjectWithData:jsonData options:0 error:&error];
        
        if (error || ![config isKindOfClass:[NSDictionary class]]) {
            NSLog(@"Error: Invalid JSON configuration: %@", error.localizedDescription);
            return;
        }

        NSNumber *maxNewTokens = config[@"max_new_tokens"];
        if ([maxNewTokens isKindOfClass:[NSNumber class]]) {
            _maxNewTokens = std::max(1, std::min(65536, [maxNewTokens intValue]));
        }
        
        const char *cString = [jsonStr UTF8String];
        std::string stdString(cString);
        _llm->set_config(stdString);
        
        NSLog(@"Configuration updated successfully");
    }
    @catch (NSException *exception) {
        NSLog(@"Exception while setting configuration: %@", exception.reason);
    }
}

- (nullable NSString *)thinkingProbePrefix {
    if (!_llm) return nil;
    const std::string marker = "MNN_thinking_probe";
    const std::vector<ChatMessage> messages = {{"user", marker}};
    const auto rendered = _llm->apply_chat_template(messages);
    const auto at = rendered.rfind(marker);
    if (at == std::string::npos) return nil;
    return [NSString stringWithUTF8String:rendered.c_str() + at + marker.size()];
}

- (BOOL)preservesAgentRoles {
    if (!_llm) return NO;
    const std::vector<ChatMessage> messages = {
        {"system", "MNN_probe_system"}, {"user", "MNN_probe_question"},
        {"assistant", "MNN_probe_call"}, {"user", "MNN_probe_result"}
    };
    const auto prompt = _llm->apply_chat_template(messages);
    return std::all_of(messages.begin(), messages.end(), [&](const ChatMessage& turn) {
        return prompt.find(turn.second) != std::string::npos;
    });
}

/**
 * Set thinking mode for the LLM engine
 * 
 * @param enabled Whether to enable thinking mode
 */
- (void)setThinkingModeEnabled:(BOOL)enabled {
    if (!_llm) {
        NSLog(@"Warning: LLM engine not initialized, cannot set thinking mode");
        return;
    }
    
    try {
        std::string configJson = R"({
            "jinja": {
                "context": {
                    "enable_thinking":)" + std::string(enabled ? "true" : "false") + R"(
                }
            }
        })";
        
        _llm->set_config(configJson);
        
        NSLog(@"Thinking mode %@", enabled ? @"enabled" : @"disabled");
        
    } catch (const std::exception& e) {
        NSLog(@"Error setting thinking mode: %s", e.what());
    } catch (...) {
        NSLog(@"Unknown error occurred while setting thinking mode");
    }
}

/**
 * Processes user input and generates streaming LLM response with enhanced error handling
 *
 * This method handles the main inference process by:
 * - Validating input parameters and model state
 * - Setting up streaming output callback with error handling
 * - Adding user input to chat history thread-safely
 * - Executing LLM inference with streaming output
 * - Handling special commands like benchmarking
 *
 * @param input The user's input text to process
 * @param output Callback block that receives streaming output chunks
 */
- (void)processInput:(NSString *)input withOutput:(OutputHandler)output {
    [self processInput:input withOutput:output showPerformance:NO];
}

- (void)setConversationContextEnabled:(BOOL)enabled {
    std::lock_guard<std::mutex> lock(_historyMutex);
    if (_conversationContextEnabled != enabled) {
        _history.clear();
    }
    _conversationContextEnabled = enabled;
}

- (void)setContextTokenLimit:(NSInteger)tokens {
    _contextTokenLimit.store((int)std::max((NSInteger)0, std::min((NSInteger)262144, tokens)));
}

- (void)recordGenerationLimit:(int)effectiveLimit contextRemaining:(int)remaining {
    auto context = _llm->getContext();
    if (_shouldStopInference.load() || _llm->stoped() || context->gen_seq_len < effectiveLimit) return;
#if __has_include(<MNN/llm/llm.hpp>)
    if (context->status != MNN::Transformer::LlmStatus::RUNNING &&
        context->status != MNN::Transformer::LlmStatus::MAX_TOKENS_FINISHED) return;
#endif
    _generationLimit = remaining >= 0 && remaining <= effectiveLimit
        ? GenerationLimit::Context : GenerationLimit::Output;
}

- (NSDictionary<NSString *, NSNumber *> *)contextUsage {
    const auto limit = _generationLimit.load();
    return @{@"inputTokens": @(_contextInputTokens.load()),
             @"generatedTokens": @(_contextGeneratedTokens.load()),
             @"budgetExhausted": @(limit == GenerationLimit::Context),
             @"outputLimitReached": @(limit == GenerationLimit::Output),
             @"availableMemoryBytes": @(os_proc_available_memory()),
             @"footprintBytes": @(CurrentTaskFootprintBytes()),
             @"cachedTokens": @(_cachedTokens.load()),
             @"workspaceTokens": @(_workspaceTokens.load()),
             @"modelBaselineBytes": @(_modelBaselineBytes.load()),
             @"kvKeyBytes": @(_kvKeyBytes), @"kvValueBytes": @(_kvValueBytes),
             @"kvScaleBytes": @(_kvScaleBytes), @"activationBytes": @(_activationBytes),
             @"metalBackend": @(_metalBackend),
             @"memorySampleID": @(_memorySampleID.load()),
             @"memorySamplePeakBytes": @(_memorySamplePeakBytes.load()),
             @"memorySampleInputTokens": @(_memorySampleInputTokens.load()),
             @"memorySampleCacheTokens": @(_memorySampleCacheTokens.load())};
}

- (void)countTokensForPrompts:(NSArray<NSDictionary *> *)prompts completion:(void (^)(NSInteger))completion {
    if (!_llm || _isProcessing.load()) { completion(-1); return; }
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        std::vector<ChatMessage> messages;
        for (NSDictionary *entry in prompts) {
            for (NSString *role in @[@"system", @"user", @"assistant"]) {
                NSString *text = entry[role];
                if ([text isKindOfClass:[NSString class]]) {
                    messages.emplace_back(role.UTF8String, text.UTF8String);
                }
            }
        }
        NSInteger count = -1;
        if (self->_llm && !self->_isProcessing.load() && !messages.empty()) {
            auto prompt = self->_llm->apply_chat_template(messages);
            // Planning counts text/template tokens only. Calling Omni's virtual
            // encoder here would run the vision/audio encoder for placeholders.
            // The inference path checks the expanded media input before prefill.
            count = self->_llm->Llm::tokenizer_encode(prompt).size();
        }
        dispatch_async(dispatch_get_main_queue(), ^{ completion(count); });
    });
}

/**
 * Processes user input and generates streaming LLM response with optional performance output
 *
 * @param input The user's input text to process
 * @param output Callback block that receives streaming output chunks
 * @param showPerformance Whether to output performance statistics after response completion
 */
- (void)processInput:(NSString *)input withOutput:(OutputHandler)output showPerformance:(BOOL)showPerformance {
    if (!_llm) {
        if (output) {
            output(@"Error: Model not loaded. Please initialize the model first.");
            output(@"<eop>");
        }
        return;
    }
    
    if (!input || input.length == 0) {
        if (output) {
            output(@"Error: Input text is empty.");
            output(@"<eop>");
        }
        return;
    } else {
        std::string legacyPrompt = [input UTF8String];
        legacyPrompt = ProcessLegacyVideoPlaceholders(legacyPrompt, std::max(1, _videoMaxFrames.load()));
        input = [NSString stringWithUTF8String:legacyPrompt.c_str()];
    }
    
    if (_isProcessing.load()) {
        if (output) {
            output(@"Error: Another inference is already in progress.");
            output(@"<eop>");
        }
        return;
    }
        
    auto* context = _llm->getContext();

    _shouldStopInference = false;
    _generationLimit = GenerationLimit::None;
    _isProcessing = true;
    
    // Store reference for block execution
    LLMInferenceEngineWrapper *blockSelf = self;
    
    // Use high priority queue for better responsiveness
    dispatch_async(dispatch_get_global_queue(DISPATCH_QUEUE_PRIORITY_HIGH, 0), ^{
        // Check if object is still valid before proceeding
        if (!blockSelf || !blockSelf->_llm) {
            NSLog(@"LLMInferenceEngineWrapper was deallocated or model unloaded during inference");
            if (blockSelf) {
                blockSelf->_isProcessing = false;
            }
            if (output) {
                dispatch_async(dispatch_get_main_queue(), ^{
                    output(@"Error: Model was unloaded during inference.");
                    output(@"<eop>");
                });
            }
            return;
        }
        
        @try {
            OptimizedLlmStreamBuffer::CallBack callback = [output](const char* str, size_t len) {
                if (output && str && len > 0) {
                    @autoreleasepool {
                        NSString *nsOutput = [[NSString alloc] initWithBytes:str
                                                                        length:len
                                                                      encoding:NSUTF8StringEncoding];
                        if (nsOutput) {
                            dispatch_async(dispatch_get_main_queue(), ^{
                                output(nsOutput);
                            });
                        }
                    }
                }
            };
            
            OptimizedLlmStreamBuffer streambuf(callback);
            std::ostream os(&streambuf);

            // Rebuild the KV/prompt cache from exactly the selected conversation.
            // This also isolates independent mode and newly started chats.
            blockSelf->_llm->reset();
            std::vector<ChatMessage> requestHistory;
            {
                std::lock_guard<std::mutex> lock(blockSelf->_historyMutex);
                if (blockSelf->_conversationContextEnabled) {
                    requestHistory = blockSelf->_history;
                }
                requestHistory.emplace_back(ChatMessage("user", [input UTF8String]));
                blockSelf->_history = requestHistory;
            }

            const int contextLimit = blockSelf->_contextTokenLimit.load();
            std::vector<int> preparedTokens;
            if (contextLimit > 0) {
                preparedTokens = blockSelf->_llm->tokenizer_encode(blockSelf->_llm->apply_chat_template(requestHistory));
                const int promptTokens = preparedTokens.size();
                blockSelf->_contextInputTokens.store(promptTokens);
                blockSelf->_contextGeneratedTokens.store(0);
                if (promptTokens >= contextLimit) {
                    dispatch_async(dispatch_get_main_queue(), ^{
                        output(@"Error: Input exceeds the context budget. Increase the context limit or shorten the message.");
                        output(@"<eop>");
                    });
                    return;
                }
            }

            bool stoppedByUser = false;
            std::string inputStr = [input UTF8String];
            int64_t peakFootprint = CurrentTaskFootprintBytes();
            #ifdef DEBUG
            if (inputStr == "benchmark") {
                [blockSelf performBenchmarkWithOutput:&os];
            } else {
            #else
            {
            #endif
                // Execute inference with enhanced stopped status checking
                @try {
#if DEBUG
                    // Debug information for prompt
                    std::string prompt_debug = "";
                    for (const auto& msg : requestHistory) {
                        prompt_debug += msg.first + ": " + msg.second + "\n";
                    }
                    NSLog(@"submitNative prompt_string_for_debug:\n%s\nmax_new_tokens_: %d", prompt_debug.c_str(), blockSelf->_maxNewTokens);
#endif
                    // dump_config may not be available in all builds of MNN; guard the call
#if defined(MNN_LLM_HAS_DUMP_CONFIG)
                    if (blockSelf->_llm) {
                        auto cfg = blockSelf->_llm->dump_config();
                        NSLog(@"[AudioWrapper] dump_config before inference (text): %s", cfg.c_str());
                    }
#else
                    NSLog(@"[AudioWrapper] dump_config not available in this build (text)");
#endif
                    NSLog(@"[AudioWrapper] Inference start (text): enable_audio_output=%@, talker_speaker=%@", blockSelf->_enableAudioOutput.load() ? @"YES" : @"NO", blockSelf->_talkerSpeaker ?: @"(nil)");
                    
                    // Start inference with initial response processing
                    // The wrapper owns the sole UI completion event. An empty
                    // engine end marker still flushes on EOS without terminating
                    // the Swift stream before performance metrics are emitted.
                    if (contextLimit > 0) {
                        blockSelf->_llm->response(preparedTokens, &os, "", 1);
                    } else {
                        blockSelf->_llm->response(requestHistory, &os, "", 1);
                    }
                    blockSelf->_contextInputTokens.store(context->prompt_len);
                    blockSelf->_contextGeneratedTokens.store(context->gen_seq_len);
                    blockSelf->_cachedTokens.store(context->prompt_len + context->gen_seq_len);
                    blockSelf->_workspaceTokens.store(std::max(blockSelf->_workspaceTokens.load(), context->prompt_len));
                    peakFootprint = std::max(peakFootprint, CurrentTaskFootprintBytes());

                    int current_size = 1;
                    int max_new_tokens = blockSelf->_maxNewTokens;
                    if (contextLimit > 0) max_new_tokens = std::min(max_new_tokens, contextLimit - context->prompt_len);

                    // Decode-rate telemetry (DEBUG): log instantaneous tok/s
                    // every 128 tokens so device logs show whether the engine
                    // itself slows down over a long generation or the UI just
                    // falls behind. stderr is used because NSLog redacts %@.
                    auto decodeStart = std::chrono::steady_clock::now();
                    auto windowStart = decodeStart;
                    int windowStartToken = 1;

                    // Continue generation with precise token-by-token control
                    while (!blockSelf->_shouldStopInference.load() &&
                           !blockSelf->_llm->stoped() &&
                           current_size < max_new_tokens) {

                        // Generate single token for maximum control
                        blockSelf->_llm->generate(1);
                        blockSelf->_contextGeneratedTokens.store(context->gen_seq_len);
                        current_size++;
                        peakFootprint = std::max(peakFootprint, CurrentTaskFootprintBytes());

                        if (current_size % 128 == 0) {
                            auto now = std::chrono::steady_clock::now();
                            double windowSec = std::chrono::duration<double>(now - windowStart).count();
                            double totalSec = std::chrono::duration<double>(now - decodeStart).count();
                            // NSLog with scalar formats: numbers stay public in
                            // device syslogs (strings get <private>-redacted,
                            // and stderr never reaches idevicesyslog at all).
                            NSLog(@"[DecodeRate] token=%d window=%.1f tok/s avg=%.1f tok/s mem=%lldMB prompt=%d",
                                    current_size, 128.0 / windowSec, current_size / totalSec,
                                    CurrentTaskFootprintBytes() >> 20,
                                    blockSelf->_llm->getContext()->prompt_len);
                            windowStart = now;
                            windowStartToken = current_size;
                        }

                        // Small delay to allow UI updates and stop signal processing
                        // std::this_thread::sleep_for(std::chrono::milliseconds(1));
                    }
                    
                    [blockSelf recordGenerationLimit:max_new_tokens contextRemaining:contextLimit > 0 ? contextLimit - context->prompt_len : -1];
                    if (!blockSelf->_shouldStopInference.load() && blockSelf->_enableAudioOutput.load()) {
                        NSLog(@"[AudioWrapper] Text generation completed, generating waveform (enable_audio_output=YES)");
                        blockSelf->_llm->generateWavform();
                        NSLog(@"[AudioWrapper] generateWavform() called");
                    } else {
                        NSLog(@"[AudioWrapper] Skipping waveform generation: stop_requested=%@, enable_audio_output=%@",
                              blockSelf->_shouldStopInference.load() ? @"YES" : @"NO",
                              blockSelf->_enableAudioOutput.load() ? @"YES" : @"NO");
                    }

                    stoppedByUser = blockSelf->_shouldStopInference.load();
                    
                    NSLog(@"Inference completed. Generated tokens: %d, Stopped by user: %s, Model stopped: %s", 
                          current_size, 
                          stoppedByUser ? "YES" : "NO",
                          blockSelf->_llm->stoped() ? "YES" : "NO");
                    
                } @catch (NSException *exception) {
                    NSLog(@"Exception during response generation: %@", exception.reason);
                    
                }

                // Drain the final short response fragment before performance and
                // completion are queued. dispatch_get_main_queue() is serial, so the
                // callback order below is preserved by the UI layer.
                os.flush();
                peakFootprint = std::max(peakFootprint, CurrentTaskFootprintBytes());

                blockSelf->_cachedTokens.store(context->prompt_len + context->gen_seq_len);
                blockSelf->_memorySamplePeakBytes.store(peakFootprint);
                blockSelf->_memorySampleInputTokens.store(context->prompt_len);
                blockSelf->_memorySampleCacheTokens.store(context->prompt_len + context->gen_seq_len);
                if (blockSelf->_memorySampleID.load() == 0 && context->prompt_len <= 512) {
                    blockSelf->_modelBaselineBytes.store(CurrentTaskFootprintBytes());
                }
                blockSelf->_memorySampleID.fetch_add(1);

                // Calculate performance metrics if requested
                if (showPerformance && context) {
                    int prompt_len = 0;
                    int decode_len = 0;
                    int64_t prefill_time = 0;
                    int64_t decode_time = 0;
                    
                    prompt_len += context->prompt_len;
                    decode_len += context->gen_seq_len;
                    prefill_time += context->prefill_us;
                    decode_time += context->decode_us;
                    
                    // Convert microseconds to seconds
                    float prefill_s = static_cast<float>(prefill_time) / 1e6f;
                    float decode_s = static_cast<float>(decode_time) / 1e6f;
                    
                    // Calculate speeds (tokens per second)
                    float prefill_speed = (prefill_s > 0.001f) ?
                        static_cast<float>(prompt_len) / prefill_s : 0.0f;
                    float decode_speed = (decode_s > 0.001f) ?
                        static_cast<float>(decode_len) / decode_s : 0.0f;
                    
                    // Format performance results in 2-line format
                    std::ostringstream performance_output;
                    performance_output << "\n\nPrefill: " << std::fixed << std::setprecision(2) << prefill_s << "s, "
                                      << prompt_len << " tokens, " << std::setprecision(2) << prefill_speed << " tokens/s\n"
                                      << "Decode: " << std::fixed << std::setprecision(2) << decode_s << "s, "
                                      << decode_len << " tokens, " << std::setprecision(2) << decode_speed << " tokens/s\n";
                    if (peakFootprint > 0) {
                        performance_output << "Peak Memory: " << std::fixed << std::setprecision(1)
                                           << (static_cast<double>(peakFootprint) / (1024.0 * 1024.0))
                                           << " MB\n";
                    }

                    // Output performance results on main queue
                    std::string perf_str = performance_output.str();
                    NSLog(@"LLM performance:%s", perf_str.c_str());
                    if (output) {
                        dispatch_async(dispatch_get_main_queue(), ^{
                            NSString *perfOutput = [NSString stringWithUTF8String:perf_str.c_str()];
                            if (perfOutput) {
                                output([@"<performance>" stringByAppendingString:perfOutput]);
                            }
                        });
                    }
                }

                // Completion must always be the final callback for this request.
                if (output) {
                    const bool failed = context && context->status == LlmStatus::INTERNAL_ERROR;
                    dispatch_async(dispatch_get_main_queue(), ^{
                        if (failed && !stoppedByUser) {
                            output(@"Error: Model inference failed. Reload the model and try again.");
                        }
                        output(stoppedByUser ? @"<stoped>" : @"<eop>");
                    });
                }
            }
        }
        @catch (NSException *exception) {
            NSLog(@"Exception during inference: %@", exception.reason);
            if (output) {
                dispatch_async(dispatch_get_main_queue(), ^{
                    output([NSString stringWithFormat:@"Error: Inference failed - %@", exception.reason]);
                    output(@"<eop>");
                });
            }
        }
        @finally {
            blockSelf->_isProcessing = false;
        }
    });
}

- (void)processMultimodalInput:(NSString *)promptTemplate
                        images:(NSDictionary<NSString *, UIImage *> *)images
                    withOutput:(OutputHandler)output
               showPerformance:(BOOL)showPerformance {
    if (!_llm) {
        if (output) {
            output(@"Error: Model not loaded. Please initialize the model first.");
            output(@"<eop>");
        }
        return;
    }
    
    if (!promptTemplate || promptTemplate.length == 0) {
        if (output) {
            output(@"Error: Prompt template is empty.");
        }
        // return;
    }
    
    if (_isProcessing.load()) {
        if (output) {
            output(@"Error: Another inference is already in progress.");
            output(@"<eop>");
        }
        return;
    }
    
    auto* context = _llm->getContext();
    
    _shouldStopInference = false;
    _generationLimit = GenerationLimit::None;
    _isProcessing = true;
    LLMInferenceEngineWrapper *blockSelf = self;
    NSDictionary<NSString *, UIImage *> *imageDict = images ?: @{};
    
    dispatch_async(dispatch_get_global_queue(DISPATCH_QUEUE_PRIORITY_HIGH, 0), ^{
        if (!blockSelf || !blockSelf->_llm) {
            if (blockSelf) {
                blockSelf->_isProcessing = false;
            }
            if (output) {
                dispatch_async(dispatch_get_main_queue(), ^{
                    output(@"Error: Model was unloaded during inference.");
                    output(@"<eop>");
                });
            }
            return;
        }
        
        @try {
            
            OptimizedLlmStreamBuffer::CallBack callback = [output](const char* str, size_t len) {
                if (output && str && len > 0) {
                    @autoreleasepool {
                        NSString *nsOutput = [[NSString alloc] initWithBytes:str
                                                                        length:len
                                                                      encoding:NSUTF8StringEncoding];
                        if (nsOutput) {
                            dispatch_async(dispatch_get_main_queue(), ^{
                                output(nsOutput);
                            });
                        }
                    }
                }
            };
            
            OptimizedLlmStreamBuffer streambuf(callback);
            std::ostream os(&streambuf);
            blockSelf->_llm->reset();
            bool stoppedByUser = false;
            
            std::string original_prompt = promptTemplate ? [promptTemplate UTF8String] : "";
            std::string sanitized_prompt = original_prompt;
            MNN::Transformer::MultimodalPrompt multimodal_input;
            std::vector<MNN::Express::VARP> retainedImageVars;
            retainedImageVars.reserve(imageDict.count);

            auto addImageForKey = [&](const std::string& key, UIImage *image, bool removeOnFailure) {
                if (!image) {
                    if (removeOnFailure) {
                        RemoveImagePlaceholder(sanitized_prompt, key);
                    }
                    return false;
                }
                auto varp = [blockSelf convertUIImageToVARP:image];
                if (!varp.get()) {
                    if (removeOnFailure) {
                        RemoveImagePlaceholder(sanitized_prompt, key);
                    }
                    NSLog(@"Warning: Failed to convert image for key %@", [NSString stringWithUTF8String:key.c_str()]);
                    return false;
                }
                retainedImageVars.push_back(varp);
                MNN::Transformer::PromptImagePart imagePart;
                imagePart.image_data = varp;
                auto info = varp->getInfo();
                if (info && info->dim.size() >= 3) {
                    imagePart.height = static_cast<int>(info->dim[1]);
                    imagePart.width = static_cast<int>(info->dim[2]);
                } else {
                    CGFloat scale = image.scale;
                    if (scale <= 0) { scale = 0.6; }
                    imagePart.width = static_cast<int>(image.size.width * scale);
                    imagePart.height = static_cast<int>(image.size.height * scale);
                }
                multimodal_input.images[key] = imagePart;
                return true;
            };

            auto placeholderKeys = ExtractImagePlaceholders(original_prompt);
            std::unordered_set<std::string> processedKeys;
            for (const auto& key : placeholderKeys) {
                if (processedKeys.count(key) > 0) {
                    continue;
                }
                processedKeys.insert(key);

                NSString *nsKey = [NSString stringWithUTF8String:key.c_str()];
                UIImage *image = imageDict[nsKey];
                if (!image) {
                    image = LoadUIImageFromPath(key);
                    if (!image) {
                        NSLog(@"[Multimodal] Image not found for key %@", nsKey ?: @"(null)");
                    }
                }
                if (!addImageForKey(key, image, true)) {
                    NSLog(@"Warning: Missing image for placeholder %@", nsKey ?: @"(null)");
                } else {
                    NSLog(@"[Multimodal] Attached image placeholder %@", nsKey ?: @"(null)");
                }
            }

            auto videoKeys = ExtractVideoPlaceholders(original_prompt);
            int autoImageIndex = 0;
            for (const auto& videoPath : videoKeys) {
                NSString *nsVideoPath = [NSString stringWithUTF8String:videoPath.c_str()];
                if (!nsVideoPath) {
                    ReplaceVideoPlaceholder(sanitized_prompt, videoPath, "");
                    continue;
                }
                int maxFrames = std::max(1, _videoMaxFrames.load());
                NSArray<UIImage *> *frames = ExtractFramesFromVideoAtPath(nsVideoPath, maxFrames);
                if (!frames || frames.count == 0) {
                    NSLog(@"Warning: Failed to extract frames for video %@", nsVideoPath);
                    ReplaceVideoPlaceholder(sanitized_prompt, videoPath, "");
                    continue;
                }
                NSLog(@"[Multimodal] Extracted %lu frames for %@", (unsigned long)frames.count, nsVideoPath);

                std::string replacement;
                for (UIImage *frame in frames) {
                    std::string autoKey = "video_auto_" + std::to_string(autoImageIndex++);
                    if (addImageForKey(autoKey, frame, false)) {
                        replacement += "<img>" + autoKey + "</img>";
                        NSLog(@"[Multimodal] Added video frame placeholder %s", autoKey.c_str());
                    }
                }
                ReplaceVideoPlaceholder(sanitized_prompt, videoPath, replacement);
            }

            auto audioKeys = ExtractAudioPlaceholders(original_prompt);
            std::unordered_set<std::string> processedAudioKeys;
            for (const auto& key : audioKeys) {
                if (key.empty() || processedAudioKeys.count(key) > 0) {
                    continue;
                }
                processedAudioKeys.insert(key);

                NSString *nsPath = [NSString stringWithUTF8String:key.c_str()];
                if (![[NSFileManager defaultManager] fileExistsAtPath:nsPath]) {
                    NSLog(@"Warning: Audio file not found for placeholder %@", nsPath);
                    RemoveAudioPlaceholder(sanitized_prompt, key);
                    continue;
                }
                NSLog(@"[Multimodal] Attached audio placeholder %@", nsPath);

                MNN::Transformer::PromptAudioPart audioPart;
                audioPart.file_path = key;
                multimodal_input.audios[key] = audioPart;
            }
            
            if (sanitized_prompt.empty() && multimodal_input.images.empty() && multimodal_input.audios.empty()) {
                sanitized_prompt = " ";
            }
            multimodal_input.prompt_template = sanitized_prompt;
            
            // Previous media is represented as text by the UI. Only the current
            // request retains image/audio objects and their placeholders.
            std::string history_prompt = sanitized_prompt;
            history_prompt = std::regex_replace(history_prompt, std::regex("<img>.*?</img>"), "[image]");
            history_prompt = std::regex_replace(history_prompt, std::regex("<audio>.*?</audio>"), "[audio]");
            history_prompt = std::regex_replace(history_prompt, std::regex("<video>.*?</video>"), "[video]");
            std::vector<ChatMessage> requestHistory;
            bool usesConversationContext = false;
            {
                std::lock_guard<std::mutex> lock(blockSelf->_historyMutex);
                usesConversationContext = blockSelf->_conversationContextEnabled;
                if (usesConversationContext) {
                    requestHistory = blockSelf->_history;
                }
                requestHistory.emplace_back(ChatMessage("user", history_prompt));
                blockSelf->_history = requestHistory;
            }
            
            bool useMultimodal = !multimodal_input.images.empty();
            // dump_config may not be available in all builds of MNN; guard the call
#if defined(MNN_LLM_HAS_DUMP_CONFIG)
            if (blockSelf->_llm) {
                auto cfg = blockSelf->_llm->dump_config();
                NSLog(@"[AudioWrapper] dump_config before inference (multimodal): %s", cfg.c_str());
            }
#else
            NSLog(@"[AudioWrapper] dump_config not available in this build (multimodal)");
#endif
            NSLog(@"[AudioWrapper] Inference start (multimodal): enable_audio_output=%@, talker_speaker=%@", blockSelf->_enableAudioOutput.load() ? @"YES" : @"NO", blockSelf->_talkerSpeaker ?: @"(nil)");
            int64_t peakFootprint = CurrentTaskFootprintBytes();
            const int contextLimit = blockSelf->_contextTokenLimit.load();
            std::vector<int> preparedTokens;
            if (contextLimit > 0) {
                auto budgetInput = multimodal_input;
                auto budgetHistory = requestHistory;
                budgetHistory.back().second = sanitized_prompt;
                budgetInput.prompt_template = usesConversationContext
                    ? blockSelf->_llm->apply_chat_template(budgetHistory)
                    : blockSelf->_llm->apply_chat_template(sanitized_prompt);
                preparedTokens = useMultimodal ? blockSelf->_llm->tokenizer_encode(budgetInput)
                                              : blockSelf->_llm->tokenizer_encode(blockSelf->_llm->apply_chat_template(requestHistory));
                const int tokens = preparedTokens.size();
                blockSelf->_contextInputTokens.store(tokens);
                blockSelf->_contextGeneratedTokens.store(0);
                if (tokens >= contextLimit) {
                    dispatch_async(dispatch_get_main_queue(), ^{
                        output(@"Error: Input exceeds the context budget. Increase the context limit or shorten the message.");
                        output(@"<eop>");
                    });
                    return;
                }
            }
            // Reuse the exact encoded input that passed the budget check.
            // Encoding media twice also executes the vision/audio encoder twice.
            if (contextLimit > 0) {
                blockSelf->_llm->response(preparedTokens, &os, "", 1);
            } else if (useMultimodal) {
                if (usesConversationContext) {
                    auto mediaHistory = requestHistory;
                    mediaHistory.back().second = sanitized_prompt;
                    multimodal_input.prompt_template = blockSelf->_llm->apply_chat_template(mediaHistory);
                    // Encode after applying the full chat template, then use the
                    // token overload so it is not wrapped as a single user turn.
                    auto tokens = blockSelf->_llm->tokenizer_encode(multimodal_input);
                    blockSelf->_llm->response(tokens, &os, "", 1);
                } else {
                    blockSelf->_llm->response(multimodal_input, &os, "", 1);
                }
            } else {
                blockSelf->_llm->response(requestHistory, &os, "", 1);
            }
            peakFootprint = std::max(peakFootprint, CurrentTaskFootprintBytes());

            int current_size = 1;
            blockSelf->_contextInputTokens.store(context->prompt_len);
            blockSelf->_contextGeneratedTokens.store(context->gen_seq_len);
            blockSelf->_cachedTokens.store(context->prompt_len + context->gen_seq_len);
            blockSelf->_workspaceTokens.store(std::max(blockSelf->_workspaceTokens.load(), context->prompt_len));
            const int max_new_tokens = contextLimit > 0 ? std::min(blockSelf->_maxNewTokens, contextLimit - context->prompt_len)
                                                       : blockSelf->_maxNewTokens;

            // Decode-rate telemetry (DEBUG): see the text-path loop for rationale.
            auto decodeStart = std::chrono::steady_clock::now();
            auto windowStart = decodeStart;

            while (!blockSelf->_shouldStopInference.load() &&
                   !blockSelf->_llm->stoped() &&
                   current_size < max_new_tokens) {
                blockSelf->_llm->generate(1);
                blockSelf->_contextGeneratedTokens.store(context->gen_seq_len);
                current_size++;
                peakFootprint = std::max(peakFootprint, CurrentTaskFootprintBytes());

                if (current_size % 128 == 0) {
                    auto now = std::chrono::steady_clock::now();
                    double windowSec = std::chrono::duration<double>(now - windowStart).count();
                    double totalSec = std::chrono::duration<double>(now - decodeStart).count();
                    NSLog(@"[DecodeRate] token=%d window=%.1f tok/s avg=%.1f tok/s mem=%lldMB prompt=%d",
                            current_size, 128.0 / windowSec, current_size / totalSec,
                            CurrentTaskFootprintBytes() >> 20,
                            blockSelf->_llm->getContext()->prompt_len);
                    windowStart = now;
                }
            }
            
            [blockSelf recordGenerationLimit:max_new_tokens contextRemaining:contextLimit > 0 ? contextLimit - context->prompt_len : -1];
            if (!blockSelf->_shouldStopInference.load() && blockSelf->_enableAudioOutput.load()) {
                NSLog(@"[AudioWrapper] Multimodal text generation completed, generating waveform (enable_audio_output=YES)");
                blockSelf->_llm->generateWavform();
                NSLog(@"[AudioWrapper] generateWavform() called");
            } else {
                NSLog(@"[AudioWrapper] Skipping waveform generation: stop_requested=%@, enable_audio_output=%@",
                      blockSelf->_shouldStopInference.load() ? @"YES" : @"NO",
                      blockSelf->_enableAudioOutput.load() ? @"YES" : @"NO");
            }

            stoppedByUser = blockSelf->_shouldStopInference.load();
            NSLog(@"Multimodal inference completed. Generated tokens: %d, Stopped by user: %s, Model stopped: %s",
                  current_size,
                  stoppedByUser ? "YES" : "NO",
                  blockSelf->_llm->stoped() ? "YES" : "NO");

            os.flush();
            peakFootprint = std::max(peakFootprint, CurrentTaskFootprintBytes());
            blockSelf->_cachedTokens.store(context->prompt_len + context->gen_seq_len);

            if (showPerformance && context) {
                int prompt_len = context->prompt_len;
                int decode_len = context->gen_seq_len;
                int64_t prefill_time = context->prefill_us;
                int64_t decode_time = context->decode_us;

                float prefill_s = static_cast<float>(prefill_time) / 1e6f;
                float decode_s = static_cast<float>(decode_time) / 1e6f;

                float prefill_speed = (prefill_s > 0.001f) ?
                    static_cast<float>(prompt_len) / prefill_s : 0.0f;
                float decode_speed = (decode_s > 0.001f) ?
                    static_cast<float>(decode_len) / decode_s : 0.0f;

                std::ostringstream performance_output;
                performance_output << "\n\nPrefill: " << std::fixed << std::setprecision(2) << prefill_s << "s, "
                                   << prompt_len << " tokens, " << std::setprecision(2) << prefill_speed << " tokens/s\n"
                                   << "Decode: " << std::fixed << std::setprecision(2) << decode_s << "s, "
                                   << decode_len << " tokens, " << std::setprecision(2) << decode_speed << " tokens/s\n";
                if (peakFootprint > 0) {
                    performance_output << "Peak Memory: " << std::fixed << std::setprecision(1)
                                       << (static_cast<double>(peakFootprint) / (1024.0 * 1024.0))
                                       << " MB\n";
                }

                std::string perf_str = performance_output.str();
                NSLog(@"Multimodal LLM performance:%s", perf_str.c_str());
                if (output) {
                    dispatch_async(dispatch_get_main_queue(), ^{
                    NSString *perfOutput = [NSString stringWithUTF8String:perf_str.c_str()];
                    if (perfOutput) {
                        output([@"<performance>" stringByAppendingString:perfOutput]);
                    }
                    });
                }
            }

            if (output) {
                const bool failed = context && context->status == LlmStatus::INTERNAL_ERROR;
                dispatch_async(dispatch_get_main_queue(), ^{
                    if (failed && !stoppedByUser) {
                        output(@"Error: Model inference failed. Reload the model and try again.");
                    }
                    output(stoppedByUser ? @"<stoped>" : @"<eop>");
                });
            }
        }
        @catch (NSException *exception) {
            NSLog(@"Exception during multimodal inference: %@", exception.reason);
            if (output) {
                dispatch_async(dispatch_get_main_queue(), ^{
                    output([NSString stringWithFormat:@"Error: Inference failed - %@", exception.reason]);
                    output(@"<eop>");
                });
            }
        }
        @finally {
            blockSelf->_isProcessing = false;
        }
    });
}

- (void)setVideoMaxFrames:(NSInteger)frames {
    int clamped = (int)std::max(1, std::min(64, (int)frames));
    _videoMaxFrames.store(clamped);
    NSLog(@"Updated video max frames to %d", clamped);
}

- (void)setEnableAudioOutput:(BOOL)enable {
    NSLog(@"[AudioWrapper] setEnableAudioOutput: %@", enable ? @"YES" : @"NO");
    _enableAudioOutput = enable;
    if (_llm) {
        // Update config with enable_audio_output
        NSString *configStr = [NSString stringWithFormat:@"{\"enable_audio_output\":%s}", enable ? "true" : "false"];
        std::string stdConfig = [configStr UTF8String];
        NSLog(@"[AudioWrapper] Updating LLM config: %s", stdConfig.c_str());
        _llm->set_config(stdConfig);
    } else {
        NSLog(@"[AudioWrapper] LLM not initialized, config will be applied when model loads");
    }
}

- (void)setTalkerSpeaker:(NSString *)speaker {
    NSLog(@"[AudioWrapper] setTalkerSpeaker: %@", speaker ?: @"(nil)");
    _talkerSpeaker = [speaker copy];
    if (_llm) {
        // Update config with talker_speaker
        NSString *escapedSpeaker = [speaker stringByReplacingOccurrencesOfString:@"\"" withString:@"\\\""];
        NSString *configStr = [NSString stringWithFormat:@"{\"talker_speaker\":\"%@\"}", escapedSpeaker];
        std::string stdConfig = [configStr UTF8String];
        NSLog(@"[AudioWrapper] Updating LLM config: %s", stdConfig.c_str());
        _llm->set_config(stdConfig);
    } else {
        NSLog(@"[AudioWrapper] LLM not initialized, config will be applied when model loads");
    }
}

- (void)setAudioWaveformCallback:(BOOL (^)(const float *, size_t, BOOL))callback {
    NSLog(@"[AudioWrapper] setAudioWaveformCallback: callback=%@, llm=%@", callback ? @"YES" : @"NO", _llm ? @"YES" : @"NO");
    _audioWaveformCallback = [callback copy];
    if (_llm && callback) {
        NSLog(@"[AudioWrapper] Registering waveform callback with LLM");
        static std::atomic<int> s_waveCallbackCount{0};
        _llm->setWavformCallback([self](const float *ptr, size_t size, bool last_chunk) -> bool {
            int cbId = ++s_waveCallbackCount;
            if (!self->_enableAudioOutput.load()) {
                NSLog(@"[AudioWrapper] Waveform callback #%d: audio output disabled, skipping (size=%zu)", cbId, size);
                return false;
            }
            if (self->_shouldStopInference.load()) {
                NSLog(@"[AudioWrapper] Waveform callback #%d: inference stopped, skipping (size=%zu)", cbId, size);
                return false;
            }
            if (self->_audioWaveformCallback) {
                // Check if data is valid
                if (ptr == nullptr || size == 0) {
                    NSLog(@"[AudioWrapper] Waveform callback #%d: invalid data (ptr=%p, size=%zu)", cbId, ptr, size);
                    return false;
                }
                
                // Log first few samples for debugging
                if (size > 0) {
                    float firstSample = ptr[0];
                    bool hasNaN = false;
                    bool hasInf = false;
                    bool hasValid = false;
                    
                    // Check first 10 samples for data quality
                    for (size_t i = 0; i < std::min(size, (size_t)10); i++) {
                        if (std::isnan(ptr[i])) hasNaN = true;
                        if (std::isinf(ptr[i])) hasInf = true;
                        if (std::isfinite(ptr[i]) && std::abs(ptr[i]) > 0.0001f) hasValid = true;
                    }
                    
                    NSLog(@"[AudioWrapper] Waveform callback #%d: forwarding to Swift (size=%zu, last_chunk=%s, first_sample=%.6f, hasNaN=%s, hasInf=%s, hasValid=%s)", 
                          cbId, size, last_chunk ? "YES" : "NO", firstSample, 
                          hasNaN ? "YES" : "NO", hasInf ? "YES" : "NO", hasValid ? "YES" : "NO");
                }
                
                BOOL shouldStop = self->_audioWaveformCallback(ptr, size, last_chunk ? YES : NO);
                if (last_chunk) {
                    NSLog(@"[AudioWrapper] Waveform callback tail at #%d", cbId);
                }
                return shouldStop;
            }
            NSLog(@"[AudioWrapper] Waveform callback #%d: no Swift callback registered (size=%zu)", cbId, size);
            return false;
        });
        NSLog(@"[AudioWrapper] Waveform callback registered successfully");
    } else if (_llm && !callback) {
        // Clear callback
        NSLog(@"[AudioWrapper] Clearing waveform callback");
        _llm->setWavformCallback(nullptr);
    } else {
        NSLog(@"[AudioWrapper] Cannot register callback: llm=%@, callback=%@", _llm ? @"YES" : @"NO", callback ? @"YES" : @"NO");
    }
}

- (MNN::Express::VARP)convertUIImageToVARP:(UIImage *)image {
    if (!image) {
        return MNN::Express::VARP();
    }
    
#if TARGET_OS_IPHONE
    CGImageRef cgImage = image.CGImage;
#else
    NSRect proposedRect = NSMakeRect(0, 0, image.size.width, image.size.height);
    CGImageRef cgImage = [image CGImageForProposedRect:&proposedRect context:nil hints:nil];
#endif
    if (!cgImage) {
        return MNN::Express::VARP();
    }
    
    size_t width = CGImageGetWidth(cgImage);
    size_t height = CGImageGetHeight(cgImage);
    NSLog(@"[Multimodal] convertUIImageToVARP source size = %zux%zu", width, height);
    if (width == 0 || height == 0) {
        return MNN::Express::VARP();
    }
    
    size_t bytesPerRow = width * 4;
    std::vector<uint8_t> rawData(height * bytesPerRow);
    
    CGColorSpaceRef colorSpace = CGColorSpaceCreateDeviceRGB();
    CGContextRef context = CGBitmapContextCreate(
        rawData.data(),
        width,
        height,
        8,
        bytesPerRow,
        colorSpace,
        kCGImageAlphaPremultipliedLast | kCGBitmapByteOrder32Big
    );
    CGColorSpaceRelease(colorSpace);
    
    if (!context) {
        return MNN::Express::VARP();
    }
    
    CGContextDrawImage(context, CGRectMake(0, 0, width, height), cgImage);
    CGContextRelease(context);
    
#if DEBUG
    if (!rawData.empty()) {
        uint8_t r = rawData[0];
        uint8_t g = rawData[1];
        uint8_t b = rawData[2];
        uint8_t a = rawData.size() > 3 ? rawData[3] : 255;
        NSLog(@"[Multimodal] Raw pixel RGBA = (%u,%u,%u,%u)", r, g, b, a);
    }
#endif

    auto varp = MNN::Express::_Input(
        {1, static_cast<int>(height), static_cast<int>(width), 3},
        MNN::Express::NHWC,
        halide_type_of<uint8_t>()
    );

    auto ptr = varp->writeMap<uint8_t>();
    if (!ptr) {
        return MNN::Express::VARP();
    }
    
    for (size_t y = 0; y < height; ++y) {
        for (size_t x = 0; x < width; ++x) {
            size_t byteIndex = y * bytesPerRow + x * 4;
            size_t pixelIndex = (y * width + x) * 3;
            ptr[pixelIndex + 0] = rawData[byteIndex + 2]; // B
            ptr[pixelIndex + 1] = rawData[byteIndex + 1]; // G
            ptr[pixelIndex + 2] = rawData[byteIndex + 0]; // R
        }
    }

#if DEBUG
    NSLog(@"[Multimodal] VARP first pixel floats (R,G,B)=(%.4f, %.4f, %.4f) for size %zux%zu",
          ptr[0], ptr[1], ptr[2], width, height);
#endif
    
    return varp;
}

/**
 * Performs benchmark testing with enhanced error handling and reporting
 *
 * @param os Output stream for benchmark results
 */
- (void)performBenchmarkWithOutput:(std::ostream *)os {
    @try {
        std::string model_dir = [[[NSBundle mainBundle] bundlePath] UTF8String];
        std::string prompt_file = model_dir + "/bench.txt";
        
        std::ifstream prompt_fs(prompt_file);
        if (!prompt_fs.is_open()) {
            *os << "Error: Could not open benchmark file at " << prompt_file << std::endl;
            return;
        }
        
        std::vector<std::string> prompts;
        std::string prompt;
        
        while (std::getline(prompt_fs, prompt)) {
            if (prompt.empty() || prompt.substr(0, 1) == "#") {
                continue;
            }
            
            // Process escape sequences
            std::string::size_type pos = 0;
            while ((pos = prompt.find("\\n", pos)) != std::string::npos) {
                prompt.replace(pos, 2, "\n");
                pos += 1;
            }
            prompts.push_back(prompt);
        }
        
        if (prompts.empty()) {
            *os << "Error: No valid prompts found in benchmark file" << std::endl;
            return;
        }
        
        // Performance metrics
        int prompt_len = 0;
        int decode_len = 0;
        int64_t prefill_time = 0;
        int64_t decode_time = 0;
        
        auto context = _llm->getContext();
        auto start_time = std::chrono::high_resolution_clock::now();
        
        for (const auto& p : prompts) {
            _llm->response(p, os, "\n");
            prompt_len += context->prompt_len;
            decode_len += context->gen_seq_len;
            prefill_time += context->prefill_us;
            decode_time += context->decode_us;
        }
        
        auto end_time = std::chrono::high_resolution_clock::now();
        auto total_time = std::chrono::duration_cast<std::chrono::milliseconds>(end_time - start_time);
        
        float prefill_s = prefill_time / 1e6;
        float decode_s = decode_time / 1e6;
        
        *os << "\n#################################\n"
            << "Benchmark Results:\n"
            << "Total prompts processed: " << prompts.size() << "\n"
            << "Total time: " << total_time.count() << " ms\n"
            << "Prompt tokens: " << prompt_len << "\n"
            << "Decode tokens: " << decode_len << "\n"
            << "Prefill time: " << std::fixed << std::setprecision(2) << prefill_s << " s\n"
            << "Decode time: " << std::fixed << std::setprecision(2) << decode_s << " s\n"
            << "Prefill speed: " << std::fixed << std::setprecision(2)
            << (prefill_s > 0 ? prompt_len / prefill_s : 0) << " tok/s\n"
            << "Decode speed: " << std::fixed << std::setprecision(2)
            << (decode_s > 0 ? decode_len / decode_s : 0) << " tok/s\n"
            << "#################################\n";
        *os << "<eop>";
    }
    @catch (NSException *exception) {
        *os << "Error during benchmark: " << [exception.reason UTF8String] << std::endl;
    }
}

/**
 * Enhanced deallocation with proper cleanup and timeout
 */
- (void)dealloc {
    NSLog(@"LLMInferenceEngineWrapper deallocating...");
    
    // Actively cancel all operations first
    [self cancelInference];
    
    // Wait for any ongoing processing to complete with timeout
    int timeout = 100; // 1 second timeout (100 * 10ms)
    while ((_isProcessing.load() || _isBenchmarkRunning.load()) && timeout > 0) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        timeout--;
    }
    
    if (timeout <= 0) {
        NSLog(@"Warning: Dealloc timeout, forcing cleanup");
        _isProcessing = false;
        _isBenchmarkRunning = false;
    }
    
    {
        std::lock_guard<std::mutex> lock(_historyMutex);
        _history.clear();
    }
    
    _llm.reset();
    NSLog(@"LLMInferenceEngineWrapper deallocation complete");
#if !__has_feature(objc_arc)
    [super dealloc];
#endif
}


/**
 * Enhanced chat history initialization with thread safety
 *
 * @param chatHistory Vector of strings representing alternating user/assistant messages
 */
- (void)init:(const std::vector<std::string>&)chatHistory {
    std::lock_guard<std::mutex> lock(_historyMutex);
    _history.clear();
    _history.emplace_back("system", "You are a helpful assistant.");
    
    for (size_t i = 0; i < chatHistory.size(); ++i) {
        _history.emplace_back(i % 2 == 0 ? "user" : "assistant", chatHistory[i]);
    }
    NSLog(@"Chat history initialized with %zu messages", chatHistory.size());
}

/**
 * Enhanced method for adding chat prompts from array with validation
 *
 * @param array NSArray containing NSDictionary objects with chat messages
 */
- (void)addPromptsFromArray:(NSArray<NSDictionary *> *)array {
    if (!array) {
        NSLog(@"Warning: Nil chat history array provided");
        return;
    }
    
    std::lock_guard<std::mutex> lock(_historyMutex);
    _history.clear();
    
    for (NSDictionary *dict in array) {
        if ([dict isKindOfClass:[NSDictionary class]]) {
            [self addPromptsFromDictionary:dict];
        } else {
            NSLog(@"Warning: Invalid dictionary in chat history array");
        }
    }
    NSLog(@"Added prompts from array with %lu items", (unsigned long)array.count);
}

/**
 * Enhanced method for adding prompts from dictionary with validation
 *
 * @param dictionary NSDictionary containing role-message key-value pairs
 */
- (void)addPromptsFromDictionary:(NSDictionary *)dictionary {
    if (!dictionary || dictionary.count == 0) {
        return;
    }
    
    for (NSString *key in dictionary) {
        NSString *value = dictionary[key];
        
        if (![key isKindOfClass:[NSString class]] || ![value isKindOfClass:[NSString class]]) {
            NSLog(@"Warning: Invalid key-value pair in chat dictionary");
            continue;
        }
        
        std::string keyString = [key UTF8String];
        std::string valueString = [value UTF8String];
        _history.emplace_back(ChatMessage(keyString, valueString));
    }
}

/**
 * Check if model is ready for inference
 *
 * @return YES if model is loaded and ready
 */
- (BOOL)isModelReady {
    return _llm != nullptr && !_isProcessing.load();
}

/**
 * Get current processing status
 *
 * @return YES if currently processing an inference request
 */
- (BOOL)isProcessing {
    return _isProcessing.load();
}

/**
 * Cancel ongoing inference (if supported)
 */
- (void)cancelInference {
    NSLog(@"Cancelling inference...");
    
    // Set all stop flags to true
    _shouldStopInference = true;
    _shouldStopBenchmark = true;
    
    // Force set processing states to false for immediate cleanup
    _isProcessing = false;
    _isBenchmarkRunning = false;
    
    NSLog(@"Inference cancellation completed - all flags set");
}

/**
 * Get chat history count
 *
 * @return Number of messages in chat history
 */
- (NSUInteger)getChatHistoryCount {
    std::lock_guard<std::mutex> lock(_historyMutex);
    return _history.size();
}

/**
 * Clear chat history
 */
- (void)clearChatHistory {
    std::lock_guard<std::mutex> lock(_historyMutex);
    _history.clear();
    _contextInputTokens.store(0);
    _contextGeneratedTokens.store(0);
    _generationLimit = GenerationLimit::None;
    NSLog(@"Chat history cleared");
}


/**
 * Initialize benchmark result structure
 */
- (BenchmarkResultCpp)initializeBenchmarkResult:(int)nPrompt nGenerate:(int)nGenerate nRepeat:(int)nRepeat kvCache:(bool)kvCache {
    BenchmarkResultCpp result;
    result.prompt_tokens = nPrompt;
    result.generate_tokens = nGenerate;
    result.repeat_count = nRepeat;
    result.kv_cache_enabled = kvCache;
    result.success = false;
    return result;
}

/**
 * Initialize LLM for benchmark and verify it's ready
 */
- (BOOL)initializeLlmForBenchmark:(BenchmarkResultCpp&)result callback:(const BenchmarkCallback&)callback {
    if (!_llm) {
        result.error_message = "LLM object is not initialized";
        if (callback.onError) callback.onError(result.error_message);
        return NO;
    }
    
    // Verify LLM context is valid before proceeding
    auto context = _llm->getContext();
    if (!context) {
        result.error_message = "LLM context is not valid - model may not be properly loaded";
        if (callback.onError) callback.onError(result.error_message);
        return NO;
    }
    
    // Clear chat history for clean benchmark
    [self clearChatHistory];
    
    // Re-verify context after reset
    context = _llm->getContext();
    if (!context) {
        result.error_message = "LLM context became invalid after reset";
        if (callback.onError) callback.onError(result.error_message);
        return NO;
    }
    
    return YES;
}

/**
 * Report benchmark progress
 */
- (void)reportBenchmarkProgress:(int)iteration nRepeat:(int)nRepeat nPrompt:(int)nPrompt nGenerate:(int)nGenerate callback:(const BenchmarkCallback&)callback {
    if (callback.onProgress) {
        BenchmarkProgressInfoCpp progressInfo;
        
        if (iteration == 0) {
            progressInfo.progress = 0;
            progressInfo.statusMessage = "Warming up...";
            progressInfo.progressType = 2; // BenchmarkProgressTypeWarmingUp
        } else {
            progressInfo.progress = (iteration * 100) / nRepeat;
            progressInfo.statusMessage = "Running test " + std::to_string(iteration) + "/" + std::to_string(nRepeat) +
                                       " (prompt=" + std::to_string(nPrompt) + ", generate=" + std::to_string(nGenerate) + ")";
            progressInfo.progressType = 3; // BenchmarkProgressTypeRunningTest
        }
        
        // Set structured data
        progressInfo.currentIteration = iteration;
        progressInfo.totalIterations = nRepeat;
        progressInfo.nPrompt = nPrompt;
        progressInfo.nGenerate = nGenerate;
        
        callback.onProgress(progressInfo);
    }
}

/**
 * Run KV cache test iteration
 */
- (BOOL)runKvCacheTest:(int)iteration nPrompt:(int)nPrompt nGenerate:(int)nGenerate
             startTime:(std::chrono::high_resolution_clock::time_point)start_time
                result:(BenchmarkResultCpp&)result callback:(const BenchmarkCallback&)callback {
    
    const int tok = 16;
    std::vector<int> tokens(nPrompt, tok);
    
    // Validate token vector
    if (tokens.empty() || nPrompt <= 0) {
        result.error_message = "Invalid token configuration for kv-cache test";
        if (callback.onError) callback.onError(result.error_message);
        return NO;
    }
    
    _llm->response(tokens, nullptr, nullptr, nGenerate);
    
    // Re-get context after response to ensure it's still valid
    auto context = _llm->getContext();
    if (!context) {
        result.error_message = "Context became invalid after response in kv-cache test " + std::to_string(iteration);
        if (callback.onError) callback.onError(result.error_message);
        return NO;
    }
    
    if (iteration > 0) { // Exclude the first performance value
        auto end_time = std::chrono::high_resolution_clock::now();
        [self processBenchmarkResults:context->prefill_us decodeTime:context->decode_us
                            startTime:start_time endTime:end_time iteration:iteration
                              nPrompt:nPrompt nGenerate:nGenerate result:result
                             callback:callback isKvCache:true];
    }
    return YES;
}

/**
 * Run llama-bench test iteration (without kv cache)
 */
- (BOOL)runLlamaBenchTest:(int)iteration nPrompt:(int)nPrompt nGenerate:(int)nGenerate
                startTime:(std::chrono::high_resolution_clock::time_point)start_time
                   result:(BenchmarkResultCpp&)result callback:(const BenchmarkCallback&)callback {
    
    const int tok = 500;
    int64_t prefill_us = 0;
    int64_t decode_us = 0;
    std::vector<int> tokens(nPrompt, tok);
    std::vector<int> tokens1(1, tok);
    
    // Validate token vectors
    if ((nPrompt > 0 && tokens.empty()) || tokens1.empty()) {
        result.error_message = "Invalid token configuration for llama-bench test " + std::to_string(iteration);
        if (callback.onError) callback.onError(result.error_message);
        return NO;
    }
    
    NSLog(@"runLlamaBenchTest nPrompt:%d, nGenerate:%d", nPrompt, nGenerate);
    
    if (nPrompt > 0) {
        NSLog(@"runLlamaBenchTest prefill begin");
        _llm->response(tokens, nullptr, nullptr, 1);
        NSLog(@"runLlamaBenchTest prefill end");
        
        auto context = _llm->getContext();
        if (!context) {
            result.error_message = "Context became invalid after prefill response in llama-bench test " + std::to_string(iteration);
            if (callback.onError) callback.onError(result.error_message);
            return NO;
        }
        prefill_us = context->prefill_us;
    }
    
    if (nGenerate > 0) {
        NSLog(@"runLlamaBenchTest generate begin");
        _llm->response(tokens1, nullptr, nullptr, nGenerate);
        NSLog(@"runLlamaBenchTest generate end");
        
        auto context = _llm->getContext();
        if (!context) {
            result.error_message = "Context became invalid after decode response in llama-bench test " + std::to_string(iteration);
            if (callback.onError) callback.onError(result.error_message);
            return NO;
        }
        decode_us = context->decode_us;
    }
    
    if (iteration > 0) { // Exclude the first performance value
        auto end_time = std::chrono::high_resolution_clock::now();
        
        [self processBenchmarkResults:prefill_us decodeTime:decode_us
                            startTime:start_time endTime:end_time iteration:iteration
                              nPrompt:nPrompt nGenerate:nGenerate result:result
                             callback:callback isKvCache:false];
        
        result.sample_times_us.push_back(prefill_us + decode_us);
        result.decode_times_us.push_back(decode_us);
        result.prefill_times_us.push_back(prefill_us);
    }
    return YES;
}

/**
 * Process and report benchmark results
 */
- (void)processBenchmarkResults:(int64_t)prefillTime decodeTime:(int64_t)decodeTime
                      startTime:(std::chrono::high_resolution_clock::time_point)start_time
                        endTime:(std::chrono::high_resolution_clock::time_point)end_time
                      iteration:(int)iteration nPrompt:(int)nPrompt nGenerate:(int)nGenerate
                         result:(BenchmarkResultCpp&)result callback:(const BenchmarkCallback&)callback
                       isKvCache:(bool)isKvCache {
    
    auto runTime = std::chrono::duration_cast<std::chrono::microseconds>(end_time - start_time).count();
    
    if (isKvCache) {
        result.prefill_times_us.push_back(prefillTime);
        result.decode_times_us.push_back(decodeTime);
    }
    
    // Convert times to seconds
    float runTimeSeconds = runTime / 1000000.0f;
    float prefillTimeSeconds = prefillTime / 1000000.0f;
    float decodeTimeSeconds = decodeTime / 1000000.0f;
    
    // Calculate speeds (tokens per second)
    float prefillSpeed = (prefillTime > 0 && nPrompt > 0) ? ((float)nPrompt / prefillTimeSeconds) : 0.0f;
    float decodeSpeed = (decodeTime > 0 && nGenerate > 0) ? ((float)nGenerate / decodeTimeSeconds) : 0.0f;
    
    // Report detailed results with structured data
    BenchmarkProgressInfoCpp detailedInfo;
    detailedInfo.progress = (iteration * 100) / result.repeat_count;
    detailedInfo.progressType = 3; // BenchmarkProgressTypeRunningTest
    detailedInfo.currentIteration = iteration;
    detailedInfo.totalIterations = result.repeat_count;
    detailedInfo.nPrompt = nPrompt;
    detailedInfo.nGenerate = nGenerate;
    detailedInfo.runTimeSeconds = runTimeSeconds;
    detailedInfo.prefillTimeSeconds = prefillTimeSeconds;
    detailedInfo.decodeTimeSeconds = decodeTimeSeconds;
    detailedInfo.prefillSpeed = prefillSpeed;
    detailedInfo.decodeSpeed = decodeSpeed;
    
    // Format detailed message
    char detailedMsg[1024];
    snprintf(detailedMsg, sizeof(detailedMsg),
        "BenchmarkService: Native Progress [%dp+%dg] (%d%%): Running test %d/%d (prompt=%d, generate=%d) runTime:%.3fs, prefillTime:%.3fs, decodeTime:%.3fs, prefillSpeed:%.2f tok/s, decodeSpeed:%.2f tok/s",
        nPrompt, nGenerate, detailedInfo.progress, iteration, result.repeat_count, nPrompt, nGenerate,
        runTimeSeconds, prefillTimeSeconds, decodeTimeSeconds, prefillSpeed, decodeSpeed);
    
    detailedInfo.statusMessage = std::string(detailedMsg);
    
    NSLog(@"%s", detailedMsg);
    
    if (callback.onProgress) {
        callback.onProgress(detailedInfo);
    }
    
    if (callback.onIterationComplete) {
        callback.onIterationComplete(std::string(detailedMsg));
    }
}

/**
 * Core benchmark implementation
 */
- (BenchmarkResultCpp)runBenchmarkCore:(int)backend threads:(int)threads useMmap:(bool)useMmap power:(int)power
                             precision:(int)precision memory:(int)memory dynamicOption:(int)dynamicOption
                               nPrompt:(int)nPrompt nGenerate:(int)nGenerate nRepeat:(int)nRepeat
                               kvCache:(bool)kvCache callback:(const BenchmarkCallback&)callback {
    
    NSLog(@"BENCHMARK: runBenchmark() STARTED!");
    NSLog(@"BENCHMARK: Parameters - nPrompt=%d, nGenerate=%d, nRepeat=%d, kvCache=%s",
          nPrompt, nGenerate, nRepeat, kvCache ? "true" : "false");
    
    // Initialize result structure
    NSLog(@"BENCHMARK: Initializing benchmark result structure");
    BenchmarkResultCpp result = [self initializeBenchmarkResult:nPrompt nGenerate:nGenerate nRepeat:nRepeat kvCache:kvCache];
    
    // Initialize LLM for benchmark
    NSLog(@"BENCHMARK: About to initialize LLM for benchmark");
    if (![self initializeLlmForBenchmark:result callback:callback]) {
        NSLog(@"BENCHMARK: initializeLlmForBenchmark FAILED!");
        return result;
    }
    NSLog(@"BENCHMARK: initializeLlmForBenchmark SUCCESS - entering benchmark loop");
    
    // Run benchmark iterations
    NSLog(@"BENCHMARK: Starting benchmark loop for %d iterations", nRepeat + 1);
    for (int i = 0; i < nRepeat + 1; ++i) {
        if (_shouldStopBenchmark.load()) {
            result.error_message = "Benchmark stopped by user";
            if (callback.onError) callback.onError(result.error_message);
            return result;
        }
        
        NSLog(@"BENCHMARK: Starting iteration %d/%d", i, nRepeat);
        auto start_time = std::chrono::high_resolution_clock::now();
        
        // Report progress
        NSLog(@"BENCHMARK: Reporting progress for iteration %d", i);
        [self reportBenchmarkProgress:i nRepeat:nRepeat nPrompt:nPrompt nGenerate:nGenerate callback:callback];
        
        // Run the actual test
        BOOL success;
        if (kvCache) {
            success = [self runKvCacheTest:i nPrompt:nPrompt nGenerate:nGenerate startTime:start_time result:result callback:callback];
        } else {
            success = [self runLlamaBenchTest:i nPrompt:nPrompt nGenerate:nGenerate startTime:start_time result:result callback:callback];
        }
        
        if (!success) {
            return result;
        }
    }
    
    // Report completion
    if (callback.onProgress) {
        BenchmarkProgressInfoCpp completionInfo;
        completionInfo.progress = 100;
        completionInfo.statusMessage = "Benchmark completed!";
        completionInfo.progressType = 5; // BenchmarkProgressTypeCompleted
        callback.onProgress(completionInfo);
    }
    
    result.success = true;
    return result;
}

/**
 * Convert C++ BenchmarkProgressInfoCpp to Objective-C BenchmarkProgressInfo
 */
- (BenchmarkProgressInfo *)convertProgressInfo:(const BenchmarkProgressInfoCpp&)cppInfo {
    BenchmarkProgressInfo *objcInfo = [[BenchmarkProgressInfo alloc] init];
    objcInfo.progress = cppInfo.progress;
    objcInfo.statusMessage = [NSString stringWithUTF8String:cppInfo.statusMessage.c_str()];
    objcInfo.progressType = (BenchmarkProgressType)cppInfo.progressType;
    objcInfo.currentIteration = cppInfo.currentIteration;
    objcInfo.totalIterations = cppInfo.totalIterations;
    objcInfo.nPrompt = cppInfo.nPrompt;
    objcInfo.nGenerate = cppInfo.nGenerate;
    objcInfo.runTimeSeconds = cppInfo.runTimeSeconds;
    objcInfo.prefillTimeSeconds = cppInfo.prefillTimeSeconds;
    objcInfo.decodeTimeSeconds = cppInfo.decodeTimeSeconds;
    objcInfo.prefillSpeed = cppInfo.prefillSpeed;
    objcInfo.decodeSpeed = cppInfo.decodeSpeed;
    return objcInfo;
}

/**
 * Convert C++ BenchmarkResultCpp to Objective-C BenchmarkResult
 */
- (BenchmarkResult *)convertBenchmarkResult:(const BenchmarkResultCpp&)cppResult {
    BenchmarkResult *objcResult = [[BenchmarkResult alloc] init];
    objcResult.success = cppResult.success;
    if (!cppResult.error_message.empty()) {
        objcResult.errorMessage = [NSString stringWithUTF8String:cppResult.error_message.c_str()];
    }
    
    // Convert timing arrays
    NSMutableArray<NSNumber *> *prefillTimes = [[NSMutableArray alloc] init];
    for (int64_t time : cppResult.prefill_times_us) {
        [prefillTimes addObject:@(time)];
    }
    objcResult.prefillTimesUs = [prefillTimes copy];
    
    NSMutableArray<NSNumber *> *decodeTimes = [[NSMutableArray alloc] init];
    for (int64_t time : cppResult.decode_times_us) {
        [decodeTimes addObject:@(time)];
    }
    objcResult.decodeTimesUs = [decodeTimes copy];
    
    NSMutableArray<NSNumber *> *sampleTimes = [[NSMutableArray alloc] init];
    for (int64_t time : cppResult.sample_times_us) {
        [sampleTimes addObject:@(time)];
    }
    objcResult.sampleTimesUs = [sampleTimes copy];
    
    objcResult.promptTokens = cppResult.prompt_tokens;
    objcResult.generateTokens = cppResult.generate_tokens;
    objcResult.repeatCount = cppResult.repeat_count;
    objcResult.kvCacheEnabled = cppResult.kv_cache_enabled;
    
    return objcResult;
}

// MARK: - Public Benchmark Methods

/**
 * Run official benchmark following llm_bench.cpp approach
 */
- (void)runOfficialBenchmarkWithBackend:(NSInteger)backend
                                threads:(NSInteger)threads
                                useMmap:(BOOL)useMmap
                                  power:(NSInteger)power
                              precision:(NSInteger)precision
                                 memory:(NSInteger)memory
                          dynamicOption:(NSInteger)dynamicOption
                                nPrompt:(NSInteger)nPrompt
                              nGenerate:(NSInteger)nGenerate
                                nRepeat:(NSInteger)nRepeat
                                kvCache:(BOOL)kvCache
                       progressCallback:(BenchmarkProgressCallback _Nullable)progressCallback
                          errorCallback:(BenchmarkErrorCallback _Nullable)errorCallback
               iterationCompleteCallback:(BenchmarkIterationCompleteCallback _Nullable)iterationCompleteCallback
                       completeCallback:(BenchmarkCompleteCallback _Nullable)completeCallback {
    
    if (_isBenchmarkRunning.load()) {
        if (errorCallback) {
            errorCallback(@"Benchmark is already running");
        }
        return;
    }
    
    if (!_llm) {
        if (errorCallback) {
            errorCallback(@"Model is not initialized");
        }
        return;
    }
    
    _isBenchmarkRunning = true;
    _shouldStopBenchmark = false;
    
    // Run benchmark in background thread
    dispatch_async(dispatch_get_global_queue(DISPATCH_QUEUE_PRIORITY_HIGH, 0), ^{
        @try {
            // Create C++ callback structure
            BenchmarkCallback cppCallback;
            
            cppCallback.onProgress = [progressCallback, self](const BenchmarkProgressInfoCpp& progressInfo) {
                if (progressCallback) {
                    BenchmarkProgressInfo *objcProgressInfo = [self convertProgressInfo:progressInfo];
                    dispatch_async(dispatch_get_main_queue(), ^{
                        progressCallback(objcProgressInfo);
                    });
                }
            };
            
            cppCallback.onError = [errorCallback](const std::string& error) {
                if (errorCallback) {
                    NSString *errorStr = [NSString stringWithUTF8String:error.c_str()];
                    dispatch_async(dispatch_get_main_queue(), ^{
                        errorCallback(errorStr);
                    });
                }
            };
            
            cppCallback.onIterationComplete = [iterationCompleteCallback](const std::string& detailed_stats) {
                if (iterationCompleteCallback) {
                    NSString *statsStr = [NSString stringWithUTF8String:detailed_stats.c_str()];
                    dispatch_async(dispatch_get_main_queue(), ^{
                        iterationCompleteCallback(statsStr);
                    });
                }
            };
            
            // Run the actual benchmark
            BenchmarkResultCpp cppResult = [self runBenchmarkCore:(int)backend
                                                          threads:(int)threads
                                                          useMmap:(bool)useMmap
                                                            power:(int)power
                                                        precision:(int)precision
                                                           memory:(int)memory
                                                    dynamicOption:(int)dynamicOption
                                                          nPrompt:(int)nPrompt
                                                        nGenerate:(int)nGenerate
                                                          nRepeat:(int)nRepeat
                                                          kvCache:(bool)kvCache
                                                         callback:cppCallback];
            
            // Convert result and call completion callback
            BenchmarkResult *objcResult = [self convertBenchmarkResult:cppResult];
            
            dispatch_async(dispatch_get_main_queue(), ^{
                if (completeCallback) {
                    completeCallback(objcResult);
                }
            });
            
        }
        @catch (NSException *exception) {
            NSLog(@"Exception during benchmark: %@", exception.reason);
            if (errorCallback) {
                dispatch_async(dispatch_get_main_queue(), ^{
                    errorCallback([NSString stringWithFormat:@"Benchmark failed: %@", exception.reason]);
                });
            }
        }
        @finally {
            self->_isBenchmarkRunning = false;
        }
    });
}

/**
 * Stop running benchmark
 */
- (void)stopBenchmark {
    _shouldStopBenchmark = true;
    NSLog(@"Benchmark stop requested");
}

/**
 * Check if benchmark is currently running
 */
- (BOOL)isBenchmarkRunning {
    return _isBenchmarkRunning.load();
}

/**
 * Process multiple prompts in a single batch and return their responses.
 * This method executes each prompt sequentially using the underlying LLM engine,
 * collects generated output without streaming to UI, and returns them in order.
 *
 * @param prompts Array of NSString prompts
 * @param completion Completion block called on main thread with responses
 */
- (void)processBatchPrompts:(NSArray<NSString *> *)prompts
                 completion:(void (^)(NSArray<NSString *> *responses))completion {
    if (!_llm) {
        if (completion) {
            dispatch_async(dispatch_get_main_queue(), ^{
                completion(@[]);
            });
        }
        return;
    }
    if (!prompts || prompts.count == 0) {
        if (completion) {
            dispatch_async(dispatch_get_main_queue(), ^{
                completion(@[]);
            });
        }
        return;
    }

    // Prevent concurrent inference while batch is running
    if (_isProcessing.load()) {
        if (completion) {
            dispatch_async(dispatch_get_main_queue(), ^{
                completion(@[]);
            });
        }
        return;
    }

    _isProcessing = true;

    dispatch_async(dispatch_get_global_queue(DISPATCH_QUEUE_PRIORITY_HIGH, 0), ^{
        NSMutableArray<NSString *> *results = [[NSMutableArray alloc] initWithCapacity:prompts.count];
        @try {
            for (NSString *prompt in prompts) {
                if (!prompt || prompt.length == 0) {
                    [results addObject:@""]; // Keep position
                    continue;
                }

                // Prepare stream buffer to accumulate output
                std::string accumulator;
                OptimizedLlmStreamBuffer::CallBack cb = [&accumulator](const char* str, size_t len) {
                    if (str && len > 0) {
                        accumulator.append(str, len);
                    }
                };
                OptimizedLlmStreamBuffer streambuf(cb);
                std::ostream os(&streambuf);

                // Reset stop flag
                self->_shouldStopInference = false;

                // Clear and set history for this prompt
                {
                    std::lock_guard<std::mutex> lock(self->_historyMutex);
                    self->_history.clear();
                    self->_history.emplace_back(ChatMessage("user", [prompt UTF8String]));
                }

                // Perform response generation similar to streaming method but without UI callbacks
                @try {
                    self->_llm->response(self->_history, &os, "<eop>", 1);

                    int current_size = 1;
                    const int max_new_tokens = self->_maxNewTokens;
                    while (!self->_shouldStopInference.load() && !self->_llm->stoped() && current_size < max_new_tokens) {
                        self->_llm->generate(1);
                        current_size++;
                    }
                } @catch (NSException *e) {
                    NSLog(@"Exception during batch response generation: %@", e.reason);
                }

                // Convert accumulated C++ string to NSString
                NSString *nsOut = [NSString stringWithUTF8String:accumulator.c_str()];
                if (!nsOut) {
                    nsOut = @"";
                }
                // Strip trailing <eop> marker if present
                if ([nsOut hasSuffix:@"<eop>"]) {
                    nsOut = [nsOut stringByReplacingOccurrencesOfString:@"<eop>" withString:@"" options:0 range:NSMakeRange(nsOut.length - 5, 5)];
                }
                [results addObject:nsOut];

                // Reset context/history between prompts
                {
                    std::lock_guard<std::mutex> lock(self->_historyMutex);
                    self->_history.clear();
                }
            }
        } @catch (NSException *exception) {
            NSLog(@"Batch processing exception: %@", exception.reason);
        }
        @finally {
            self->_isProcessing = false;
            if (completion) {
                dispatch_async(dispatch_get_main_queue(), ^{
                    completion([results copy]);
                });
            }
        }
    });
}

@end
