#include <jni.h>
#include <memory>
#include "diffusion_session.h"
#include "nlohmann/json.hpp"
#include "mls_log.h"
#include "jni_utils.hpp"

using namespace mls;
using namespace mls::jni;
using namespace nlohmann;

extern "C" {

JNIEXPORT void JNICALL Java_com_alibaba_mnnllm_android_llm_DiffusionSession_resetNative(JNIEnv*, jobject, jlong) {}

JNIEXPORT void JNICALL Java_com_alibaba_mnnllm_android_llm_DiffusionSession_releaseNative(JNIEnv*, jobject, jlong id) {
    delete reinterpret_cast<DiffusionSession*>(id);
}

JNIEXPORT jlong JNICALL Java_com_alibaba_mnnllm_android_llm_DiffusionSession_initNative(JNIEnv* env, jobject thiz,
                                                                                        jstring config_path,
                                                                                        jstring extra_config_j) {
    return guarded(env, [&]() -> jlong {
        if (!config_path) {
            return 0;
        }
        const auto path = toStdString(env, config_path), extra = toStdString(env, extra_config_j);
        if (env->ExceptionCheck()) {
            return 0;
        }
        json cfg = json::parse(extra, nullptr, false);
        auto session = std::make_unique<DiffusionSession>(path, readMemoryMode(cfg));
        if (!session->IsLoaded()) {
            MNN_ERROR("DiffusionSession: model load failed under %s", path.c_str());
            return 0;
        }
        return reinterpret_cast<jlong>(session.release());
    });
}

JNIEXPORT jobject JNICALL Java_com_alibaba_mnnllm_android_llm_DiffusionSession_submitDiffusionNative(
    JNIEnv* env, jobject thiz, jlong instance_id, jstring input, jstring joutput_path, jint iter_num, jint random_seed,
    jobject progress_listener) {
    return guarded(env, [&]() -> jobject {
        auto* session = reinterpret_cast<DiffusionSession*>(instance_id);
        if (!session) {
            return errorMap(env, "Diffusion session is not loaded");
        }
        if (!input || !joutput_path) {
            return errorMap(env, "Diffusion request is missing the prompt or the output path", false);
        }
        const auto prompt = toStdString(env, input), output = toStdString(env, joutput_path);
        ProgressListener listener(env, progress_listener);
        if (env->ExceptionCheck()) {
            return nullptr;
        }
        const auto start = std::chrono::high_resolution_clock::now();
        bool success = false;
        try {
            success = session->Run(prompt, output, iter_num, random_seed, [&](int progress) {
                guarded(env, [&] { listener.onProgress(std::to_string(progress)); });
            });
        } catch (const std::bad_alloc&) {
            throw;
        } catch (const std::exception& e) {
            MNN_ERROR("Diffusion generation failed: %s", e.what());
        } catch (...) {
            MNN_ERROR("Diffusion generation failed with an unknown exception");
        }
        if (env->ExceptionCheck()) {
            return nullptr;
        }
        const auto duration =
            std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::high_resolution_clock::now() - start)
                .count();
        JavaMap result(env);
        if (!success) {
            result.putBool("error", true);
            result.putString("message", "Image generation failed, see logcat for the native error");
            result.putBool("session_invalid", true);
        }
        result.putLong("total_timeus", duration);
        return result.release();
    });
}
}
