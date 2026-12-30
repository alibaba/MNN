#include <android/log.h>
#include <jni.h>
#include <memory>
#include <limits>
#include "llm_session.h"
#include "mls_log.h"
#include "jni_utils.hpp"

using json = nlohmann::json;
using namespace mls::jni;

namespace {
JavaVM* g_jvm = nullptr;

json parseObjectOrEmpty(const std::string& text, const char* what) {
    json parsed = json::parse(text, nullptr, false);
    if (parsed.is_object()) {
        return parsed;
    }
    MNN_ERROR("initNative: %s is not a JSON object, using defaults\n", what);
    return json::object();
}

bool requireSession(JNIEnv* env, mls::LlmSession* session) {
    if (env->ExceptionCheck()) {
        return false;
    }
    if (session && session->isModelReady() && !session->lastEngineError()) {
        return true;
    }
    throwException(env, "java/lang/IllegalStateException",
                   session && session->lastEngineError() ? session->lastEngineError() : "LLM is not loaded");
    return false;
}

void putStats(JavaMap& result, const MNN::Transformer::LlmContext* ctx) {
    result.putLong("prompt_len", ctx->prompt_len);
    result.putLong("decode_len", ctx->gen_seq_len);
    result.putLong("vision_time", ctx->vision_us);
    result.putLong("audio_time", ctx->audio_us);
    result.putLong("prefill_time", ctx->prefill_us);
    result.putLong("decode_time", ctx->decode_us);
}

jintArray makeIntArray(JNIEnv* env, const jint* values, jsize count) {
    LocalRef<jintArray> arr(env, env->NewIntArray(count));
    if (!arr.get() || env->ExceptionCheck()) {
        return nullptr;
    }
    env->SetIntArrayRegion(arr.get(), 0, count, values);
    return env->ExceptionCheck() ? nullptr : arr.release();
}

bool readPairList(JNIEnv* env, jobject list, std::vector<mls::PromptItem>& out) {
    LocalRef<jclass> listCls(env, env->GetObjectClass(list));
    jmethodID sizeM =
        listCls.get() && !env->ExceptionCheck() ? env->GetMethodID(listCls.get(), "size", "()I") : nullptr;
    jmethodID getM =
        sizeM && !env->ExceptionCheck() ? env->GetMethodID(listCls.get(), "get", "(I)Ljava/lang/Object;") : nullptr;
    LocalRef<jclass> pairCls(env, getM && !env->ExceptionCheck() ? env->FindClass("android/util/Pair") : nullptr);
    jfieldID f1 = pairCls.get() && !env->ExceptionCheck()
                      ? env->GetFieldID(pairCls.get(), "first", "Ljava/lang/Object;")
                      : nullptr;
    jfieldID f2 =
        f1 && !env->ExceptionCheck() ? env->GetFieldID(pairCls.get(), "second", "Ljava/lang/Object;") : nullptr;
    if (!f2 || env->ExceptionCheck()) {
        return false;
    }
    const jint size = env->CallIntMethod(list, sizeM);
    if (env->ExceptionCheck()) {
        return false;
    }
    for (jint i = 0; i < size; ++i) {
        LocalRef<jobject> pair(env, env->CallObjectMethod(list, getM, i));
        if (env->ExceptionCheck()) {
            return false;
        }
        if (!pair.get()) {
            continue;
        }
        LocalRef<jstring> role(env, static_cast<jstring>(env->GetObjectField(pair.get(), f1)));
        LocalRef<jstring> content(env, static_cast<jstring>(env->GetObjectField(pair.get(), f2)));
        if (env->ExceptionCheck()) {
            return false;
        }
        if (!role.get() || !content.get()) {
            continue;
        }
        auto r = toStdString(env, role.get()), c = toStdString(env, content.get());
        if (env->ExceptionCheck()) {
            return false;
        }
        out.emplace_back(std::move(r), std::move(c));
    }
    return true;
}

struct AudioListener {
    JavaVM* vm = nullptr;
    jobject listener = nullptr;
    jmethodID method = nullptr;
    ~AudioListener() {
        if (!vm || !listener) {
            return;
        }
        JNIEnv* env = nullptr;
        const bool detach = vm->GetEnv(reinterpret_cast<void**>(&env), JNI_VERSION_1_6) != JNI_OK;
        if (detach && vm->AttachCurrentThread(&env, nullptr) != JNI_OK) {
            return;
        }
        if (env) {
            env->DeleteGlobalRef(listener);
        }
        if (detach) {
            vm->DetachCurrentThread();
        }
    }
};

jobject benchmarkResult(JNIEnv* env, jobject instance, bool success, const std::string& message) {
    if (env->ExceptionCheck()) {
        return nullptr;
    }
    LocalRef<jclass> cls(env, env->FindClass("com/alibaba/mnnllm/android/benchmark/BenchmarkResult"));
    jmethodID ctor = cls.get() && !env->ExceptionCheck()
                         ? env->GetMethodID(cls.get(), "<init>",
                                            "(Lcom/alibaba/mnnllm/android/benchmark/TestInstance;ZLjava/lang/String;)V")
                         : nullptr;
    if (!ctor || env->ExceptionCheck()) {
        return nullptr;
    }
    LocalRef<jstring> error(env, success ? nullptr : newJString(env, message));
    if (env->ExceptionCheck() || (!success && !error.get())) {
        return nullptr;
    }
    return env->NewObject(cls.get(), ctor, instance, static_cast<jboolean>(success), error.get());
}
} // namespace

bool ReportLlmSetConfigToFirebase(const std::string& stage, const std::string& config_json) {
    if (!g_jvm) {
        return true;
    }
    JNIEnv* env = nullptr;
    if (g_jvm->GetEnv(reinterpret_cast<void**>(&env), JNI_VERSION_1_4) != JNI_OK || !env) {
        return true;
    }
    const bool ok = guarded(env, [&]() -> bool {
        LocalRef<jclass> cls(env, env->FindClass("com/alibaba/mnnllm/android/utils/CrashReportContext"));
        jmethodID m =
            cls.get() && !env->ExceptionCheck()
                ? env->GetStaticMethodID(cls.get(), "reportLlmSetConfig", "(Ljava/lang/String;Ljava/lang/String;)V")
                : nullptr;
        LocalRef<jstring> s(env, m ? newJString(env, stage) : nullptr);
        LocalRef<jstring> c(env, s.get() ? newJString(env, config_json) : nullptr);
        if (!c.get() || env->ExceptionCheck()) {
            return false;
        }
        env->CallStaticVoidMethod(cls.get(), m, s.get(), c.get());
        return !env->ExceptionCheck();
    });
    if (!ok && env->ExceptionCheck()) {
        LocalRef<jthrowable> ex(env, env->ExceptionOccurred());
        env->ExceptionClear();
        LocalRef<jclass> oom(env, env->FindClass("java/lang/OutOfMemoryError"));
        if (oom.get() && ex.get() && env->IsInstanceOf(ex.get(), oom.get())) {
            env->Throw(ex.get());
            return false;
        }
        env->ExceptionClear();
    }
    return true;
}

extern "C" {

JNIEXPORT jint JNI_OnLoad(JavaVM* vm, void*) {
    g_jvm = vm;
    return JNI_VERSION_1_4;
}
JNIEXPORT void JNI_OnUnload(JavaVM*, void*) {
    g_jvm = nullptr;
}

JNIEXPORT jlong JNICALL Java_com_alibaba_mnnllm_android_llm_LlmSession_initNative(
    JNIEnv* env, jobject, jstring modelDir, jobject chat_history, jstring mergeConfigStr, jstring configJsonStr) {
    return guarded(env, [&]() -> jlong {
        const std::string model = toStdString(env, modelDir), merged = toStdString(env, mergeConfigStr),
                          extra = toStdString(env, configJsonStr);
        std::vector<std::string> history;
        if (env->ExceptionCheck() || !readStringList(env, chat_history, history)) {
            return 0;
        }
        auto session = std::make_unique<mls::LlmSession>(model, parseObjectOrEmpty(merged, "merged config"),
                                                         parseObjectOrEmpty(extra, "extra config"), std::move(history));
        if (!session->Load() || !session->isModelReady()) {
            const std::string& err = session->getLastLoadError();
            MNN_ERROR("Model load failed: %s", err.c_str());
            throwException(env, "java/lang/IllegalStateException", err.empty() ? "Model load failed" : err.c_str());
            return 0;
        }
        return env->ExceptionCheck() ? 0 : reinterpret_cast<jlong>(session.release());
    });
}

JNIEXPORT jobject JNICALL Java_com_alibaba_mnnllm_android_llm_LlmSession_submitNative(JNIEnv* env, jobject,
                                                                                      jlong llmPtr, jstring inputStr,
                                                                                      jboolean,
                                                                                      jobject progressListener) {
    return guarded(env, [&]() -> jobject {
        auto* session = reinterpret_cast<mls::LlmSession*>(llmPtr);
        if (!session || !session->isModelReady()) {
            return errorMap(env, "Failed, Chat is not ready!");
        }
        if (!progressListener) {
            return errorMap(env, "Progress listener is missing", false);
        }
        const std::string input = toStdString(env, inputStr);
        ProgressListener progress(env, progressListener);
        if (env->ExceptionCheck()) {
            return nullptr;
        }
        const auto* ctx = session->Response(
            input,
            [&](const std::string& text, bool end) {
                return env->ExceptionCheck() || guarded(env, [&] { return progress.onProgress(text, end); });
            },
            [&] { return env->ExceptionCheck(); });
        if (env->ExceptionCheck()) {
            return nullptr;
        }
        if (!ctx || session->lastEngineError()) {
            return errorMap(env, session->lastEngineError() ? session->lastEngineError() : "generation_failed");
        }
        const auto stats = session->lastResponseStats();
        JavaMap result(env);
        if (stats.context_too_long) {
            result.putBool("error", true);
            result.putString("message", "context_too_long");
            result.putLong("context_limit", stats.context_limit);
            return result.release();
        }
        putStats(result, ctx);
        result.putLong("context_tokens", stats.context_tokens);
        result.putLong("context_limit", stats.context_limit);
        result.putBool("context_truncated", stats.truncated);
        result.putLong("peak_anon_kb", stats.peak_anon_kb);
        return result.release();
    });
}

JNIEXPORT jintArray JNICALL Java_com_alibaba_mnnllm_android_llm_LlmSession_prepareContextNative(JNIEnv* env, jobject,
                                                                                                jlong llmPtr,
                                                                                                jstring promptStr) {
    return guarded(env, [&]() -> jintArray {
        auto* session = reinterpret_cast<mls::LlmSession*>(llmPtr);
        if (!requireSession(env, session)) {
            return nullptr;
        }
        const std::string prompt = toStdString(env, promptStr);
        if (env->ExceptionCheck()) {
            return nullptr;
        }
        const auto c = session->prepareContext(prompt);
        if (!requireSession(env, session)) {
            return nullptr;
        }
        const jint v[4] = {c.tokens, c.budget, c.limit, static_cast<jint>(c.action)};
        return makeIntArray(env, v, 4);
    });
}

JNIEXPORT jobject JNICALL Java_com_alibaba_mnnllm_android_llm_LlmSession_compressContextNative(JNIEnv* env, jobject,
                                                                                               jlong llmPtr) {
    return guarded(env, [&]() -> jobject {
        auto* session = reinterpret_cast<mls::LlmSession*>(llmPtr);
        if (!requireSession(env, session)) {
            return nullptr;
        }
        const auto c = session->compressContext();
        if (!requireSession(env, session)) {
            return nullptr;
        }
        JavaMap r(env);
        r.putBool("success", c.success);
        r.putString("summary", c.summary);
        r.putLong("kept_user_turns", c.kept_user_turns);
        return r.release();
    });
}

JNIEXPORT jint JNICALL Java_com_alibaba_mnnllm_android_llm_LlmSession_countContextTokensNative(JNIEnv* env, jobject,
                                                                                               jlong llmPtr) {
    return guarded(env, [&]() -> jint {
        auto* session = reinterpret_cast<mls::LlmSession*>(llmPtr);
        if (!requireSession(env, session)) {
            return 0;
        }
        const int tokens = session->countContextTokens();
        return requireSession(env, session) ? tokens : 0;
    });
}

JNIEXPORT jintArray JNICALL Java_com_alibaba_mnnllm_android_llm_LlmSession_contextLimitsNative(JNIEnv* env, jobject,
                                                                                               jlong llmPtr) {
    return guarded(env, [&]() -> jintArray {
        auto* session = reinterpret_cast<mls::LlmSession*>(llmPtr);
        const jint v[2] = {session ? session->contextLimit() : 0, session ? session->modelMaxContext() : 0};
        return makeIntArray(env, v, 2);
    });
}

JNIEXPORT void JNICALL Java_com_alibaba_mnnllm_android_llm_LlmSession_cancelContextWorkNative(JNIEnv*, jobject,
                                                                                              jlong llmPtr) {
    if (auto* session = reinterpret_cast<mls::LlmSession*>(llmPtr)) {
        session->cancelContextWork();
    }
}

JNIEXPORT jobject JNICALL Java_com_alibaba_mnnllm_android_llm_LlmSession_submitFullHistoryNative(
    JNIEnv* env, jobject, jlong llmPtr, jobject historyList, jobject progressListener) {
    return guarded(env, [&]() -> jobject {
        auto* session = reinterpret_cast<mls::LlmSession*>(llmPtr);
        if (!session || !session->isModelReady()) {
            return errorMap(env, "Failed, Chat is not ready!");
        }
        if (!historyList || !progressListener) {
            return errorMap(env, "History or progress listener is missing", false);
        }
        std::vector<mls::PromptItem> history;
        if (!readPairList(env, historyList, history)) {
            return nullptr;
        }
        ProgressListener progress(env, progressListener);
        if (env->ExceptionCheck()) {
            return nullptr;
        }
        const auto* ctx = session->ResponseWithHistory(
            history,
            [&](const std::string& text, bool end) {
                return env->ExceptionCheck() || guarded(env, [&] { return progress.onProgress(text, end); });
            },
            [&] { return env->ExceptionCheck(); });
        if (env->ExceptionCheck()) {
            return nullptr;
        }
        if (!ctx || session->lastEngineError()) {
            return errorMap(env, session->lastEngineError() ? session->lastEngineError() : "generation_failed");
        }
        JavaMap result(env);
        putStats(result, ctx);
        return result.release();
    });
}

JNIEXPORT void JNICALL Java_com_alibaba_mnnllm_android_llm_LlmSession_resetNative(JNIEnv* env, jobject, jlong ptr) {
    guarded(env, [&] {
        if (auto* s = reinterpret_cast<mls::LlmSession*>(ptr)) {
            s->Reset();
        }
    });
}

JNIEXPORT void JNICALL Java_com_alibaba_mnnllm_android_llm_LlmSession_replaceHistoryNative(JNIEnv* env, jobject,
                                                                                           jlong ptr,
                                                                                           jobject historyList,
                                                                                           jstring contextSummary) {
    guarded(env, [&] {
        auto* session = reinterpret_cast<mls::LlmSession*>(ptr);
        if (!session) {
            return;
        }
        std::vector<std::string> history;
        if (!readStringList(env, historyList, history)) {
            return;
        }
        const std::string summary = contextSummary ? toStdString(env, contextSummary) : std::string();
        if (!env->ExceptionCheck()) {
            session->ReplaceHistory(history, summary);
        }
    });
}

JNIEXPORT jboolean JNICALL Java_com_alibaba_mnnllm_android_llm_LlmSession_setWavformCallbackNative(JNIEnv* env, jobject,
                                                                                                   jlong ptr,
                                                                                                   jobject listener) {
    return guarded(env, [&]() -> jboolean {
        auto* session = reinterpret_cast<mls::LlmSession*>(ptr);
        if (!listener || !requireSession(env, session)) {
            return JNI_FALSE;
        }
        auto binding = std::make_shared<AudioListener>();
        if (env->GetJavaVM(&binding->vm) != JNI_OK || !binding->vm) {
            return JNI_FALSE;
        }
        LocalRef<jclass> cls(env, env->GetObjectClass(listener));
        binding->method =
            cls.get() && !env->ExceptionCheck() ? env->GetMethodID(cls.get(), "onAudioData", "([FZ)Z") : nullptr;
        binding->listener = binding->method && !env->ExceptionCheck() ? env->NewGlobalRef(listener) : nullptr;
        if (!binding->listener || env->ExceptionCheck()) {
            return JNI_FALSE;
        }
        session->SetWavformCallback([binding, session](const float* data, size_t size, bool end) {
            JNIEnv* cbEnv = nullptr;
            const bool detach = binding->vm->GetEnv(reinterpret_cast<void**>(&cbEnv), JNI_VERSION_1_6) != JNI_OK;
            if ((detach && binding->vm->AttachCurrentThread(&cbEnv, nullptr) != JNI_OK) || !cbEnv) {
                session->failAudioCallback();
                return true;
            }
            bool stop = guarded(cbEnv, [&]() -> bool {
                if (size > static_cast<size_t>(std::numeric_limits<jsize>::max()) || (!data && size)) {
                    throwException(cbEnv, "java/lang/IllegalStateException", "Invalid native audio buffer");
                    return true;
                }
                LocalRef<jfloatArray> arr(cbEnv, cbEnv->NewFloatArray(static_cast<jsize>(size)));
                if (!arr.get() || cbEnv->ExceptionCheck()) {
                    return true;
                }
                if (size) {
                    cbEnv->SetFloatArrayRegion(arr.get(), 0, static_cast<jsize>(size), data);
                }
                if (cbEnv->ExceptionCheck()) {
                    return true;
                }
                const auto res =
                    cbEnv->CallBooleanMethod(binding->listener, binding->method, arr.get(), static_cast<jboolean>(end));
                return cbEnv->ExceptionCheck() || res == JNI_TRUE;
            });
            if (cbEnv->ExceptionCheck()) {
                session->failAudioCallback();
                stop = true;
            }
            if (detach) {
                binding->vm->DetachCurrentThread();
            }
            return stop;
        });
        return JNI_TRUE;
    });
}

JNIEXPORT jstring JNICALL Java_com_alibaba_mnnllm_android_llm_LlmSession_getDebugInfoNative(JNIEnv* env, jobject,
                                                                                            jlong ptr) {
    return guarded(env, [&] {
        auto* s = reinterpret_cast<mls::LlmSession*>(ptr);
        return newJString(env, s ? s->getDebugInfo() : "");
    });
}
JNIEXPORT jstring JNICALL Java_com_alibaba_mnnllm_android_llm_LlmSession_dumpConfigNative(JNIEnv* env, jobject,
                                                                                          jlong ptr) {
    return guarded(env, [&] {
        auto* s = reinterpret_cast<mls::LlmSession*>(ptr);
        return newJString(env, s ? s->dumpConfig() : "{}");
    });
}
JNIEXPORT void JNICALL Java_com_alibaba_mnnllm_android_llm_LlmSession_releaseNative(JNIEnv*, jobject, jlong ptr) {
    delete reinterpret_cast<mls::LlmSession*>(ptr);
}
JNIEXPORT void JNICALL Java_com_alibaba_mnnllm_android_llm_LlmSession_updateMaxNewTokensNative(JNIEnv*, jobject,
                                                                                               jlong ptr, jint tokens) {
    if (auto* s = reinterpret_cast<mls::LlmSession*>(ptr)) {
        s->SetMaxNewTokens(tokens);
    }
}
JNIEXPORT void JNICALL Java_com_alibaba_mnnllm_android_llm_LlmSession_updateSystemPromptNative(JNIEnv* env, jobject,
                                                                                               jlong ptr, jstring p) {
    guarded(env, [&] {
        auto* s = reinterpret_cast<mls::LlmSession*>(ptr);
        auto t = toStdString(env, p);
        if (s && !env->ExceptionCheck()) {
            s->setSystemPrompt(t);
        }
    });
}
JNIEXPORT void JNICALL Java_com_alibaba_mnnllm_android_llm_LlmSession_updateConfigNative(JNIEnv* env, jobject,
                                                                                         jlong ptr, jstring c) {
    guarded(env, [&] {
        auto* s = reinterpret_cast<mls::LlmSession*>(ptr);
        auto t = toStdString(env, c);
        if (s && !env->ExceptionCheck()) {
            s->updateConfig(t);
        }
    });
}
JNIEXPORT void JNICALL Java_com_alibaba_mnnllm_android_llm_LlmSession_updateEnableAudioOutputNative(JNIEnv*, jobject,
                                                                                                    jlong ptr,
                                                                                                    jboolean en) {
    if (auto* s = reinterpret_cast<mls::LlmSession*>(ptr)) {
        s->enableAudioOutput(en);
    }
}
JNIEXPORT jstring JNICALL Java_com_alibaba_mnnllm_android_llm_LlmSession_getSystemPromptNative(JNIEnv* env, jobject,
                                                                                               jlong ptr) {
    return guarded(env, [&]() -> jstring {
        auto* s = reinterpret_cast<mls::LlmSession*>(ptr);
        return s ? newJString(env, s->getSystemPrompt()) : nullptr;
    });
}
JNIEXPORT void JNICALL Java_com_alibaba_mnnllm_android_llm_LlmSession_clearHistoryNative(JNIEnv* env, jobject,
                                                                                         jlong ptr) {
    guarded(env, [&] {
        if (auto* s = reinterpret_cast<mls::LlmSession*>(ptr)) {
            s->clearHistory();
        }
    });
}

JNIEXPORT jobject JNICALL Java_com_alibaba_mnnllm_android_llm_LlmSession_runBenchmarkNative(
    JNIEnv* env, jobject, jlong ptr, jint backend, jint threads, jboolean useMmap, jint power, jint precision,
    jint memory, jint dynamicOption, jint nPrompt, jint nGenerate, jint nRepeat, jboolean kvCache, jobject testInstance,
    jobject callback) {
    return guarded(env, [&]() -> jobject {
        auto* session = reinterpret_cast<mls::LlmSession*>(ptr);
        if (!session || !session->isModelReady() || !testInstance || !callback) {
            return benchmarkResult(env, testInstance, false, "LLM session or benchmark callback is not initialized");
        }
        LocalRef<jclass> cbCls(env, env->GetObjectClass(callback));
        jmethodID onProgress = cbCls.get() && !env->ExceptionCheck()
                                   ? env->GetMethodID(cbCls.get(), "onProgress",
                                                      "(Lcom/alibaba/mnnllm/android/benchmark/BenchmarkProgress;)V")
                                   : nullptr;
        jmethodID onError = onProgress && !env->ExceptionCheck()
                                ? env->GetMethodID(cbCls.get(), "onBenchmarkError", "(ILjava/lang/String;)V")
                                : nullptr;
        LocalRef<jclass> progCls(env, onError && !env->ExceptionCheck()
                                          ? env->FindClass("com/alibaba/mnnllm/android/benchmark/BenchmarkProgress")
                                          : nullptr);
        jmethodID progCtor = progCls.get() && !env->ExceptionCheck()
                                 ? env->GetMethodID(progCls.get(), "<init>", "(ILjava/lang/String;IIIIIFFFFF)V")
                                 : nullptr;
        if (!progCtor || env->ExceptionCheck()) {
            return nullptr;
        }
        mls::LlmSession::BenchmarkCallback cbs;
        cbs.shouldAbort = [&] { return env->ExceptionCheck(); };
        cbs.onProgress = [&](const mls::LlmSession::BenchmarkProgressInfo& i) {
            guarded(env, [&] {
                LocalRef<jstring> text(env, newJString(env, i.statusMessage));
                if (!text.get() || env->ExceptionCheck()) {
                    return;
                }
                LocalRef<jobject> p(
                    env,
                    env->NewObject(progCls.get(), progCtor, static_cast<jint>(i.progress), text.get(),
                                   static_cast<jint>(i.progressType), static_cast<jint>(i.currentIteration),
                                   static_cast<jint>(i.totalIterations), static_cast<jint>(i.nPrompt),
                                   static_cast<jint>(i.nGenerate), static_cast<jfloat>(i.runTimeSeconds),
                                   static_cast<jfloat>(i.prefillTimeSeconds), static_cast<jfloat>(i.decodeTimeSeconds),
                                   static_cast<jfloat>(i.prefillSpeed), static_cast<jfloat>(i.decodeSpeed)));
                if (p.get() && !env->ExceptionCheck()) {
                    env->CallVoidMethod(callback, onProgress, p.get());
                }
            });
        };
        cbs.onError = [&](const std::string& e) {
            guarded(env, [&] {
                LocalRef<jstring> t(env, newJString(env, e));
                if (t.get() && !env->ExceptionCheck()) {
                    env->CallVoidMethod(callback, onError, 0, t.get());
                }
            });
        };
        cbs.onIterationComplete = [&](const std::string& d) {
            if (env->ExceptionCheck()) {
                return;
            }
            mls::LlmSession::BenchmarkProgressInfo info;
            info.progress = -1;
            info.statusMessage = d;
            cbs.onProgress(info);
        };
        const auto result = session->runBenchmark(backend, threads, useMmap, power, precision, memory, dynamicOption,
                                                  nPrompt, nGenerate, nRepeat, kvCache, cbs);
        if (env->ExceptionCheck()) {
            return nullptr;
        }
        if (result.success) {
            LocalRef<jclass> instCls(env, env->GetObjectClass(testInstance));
            LocalRef<jclass> listCls(env, instCls.get() && !env->ExceptionCheck() ? env->FindClass("java/util/List")
                                                                                  : nullptr);
            jmethodID add = listCls.get() && !env->ExceptionCheck()
                                ? env->GetMethodID(listCls.get(), "add", "(Ljava/lang/Object;)Z")
                                : nullptr;
            LocalRef<jclass> longCls(env, add && !env->ExceptionCheck() ? env->FindClass("java/lang/Long") : nullptr);
            jmethodID ctor =
                longCls.get() && !env->ExceptionCheck() ? env->GetMethodID(longCls.get(), "<init>", "(J)V") : nullptr;
            if (!ctor || env->ExceptionCheck()) {
                return nullptr;
            }
            auto append = [&](const char* getter, const std::vector<int64_t>& vals) -> bool {
                jmethodID m = env->GetMethodID(instCls.get(), getter, "()Ljava/util/List;");
                LocalRef<jobject> list(env,
                                       m && !env->ExceptionCheck() ? env->CallObjectMethod(testInstance, m) : nullptr);
                if (env->ExceptionCheck()) {
                    return false;
                }
                if (!list.get()) {
                    throwException(env, "java/lang/IllegalStateException", "Benchmark timing list is null");
                    return false;
                }
                for (int64_t v : vals) {
                    LocalRef<jobject> b(env, env->NewObject(longCls.get(), ctor, static_cast<jlong>(v)));
                    if (!b.get() || env->ExceptionCheck()) {
                        return false;
                    }
                    env->CallBooleanMethod(list.get(), add, b.get());
                    if (env->ExceptionCheck()) {
                        return false;
                    }
                }
                return true;
            };
            if (!append("getPrefillUs", result.prefill_times_us) || !append("getDecodeUs", result.decode_times_us) ||
                !append("getSamplesUs", result.sample_times_us)) {
                return nullptr;
            }
        }
        return benchmarkResult(env, testInstance, result.success, result.error_message);
    });
}
}
