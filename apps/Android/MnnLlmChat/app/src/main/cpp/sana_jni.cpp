#include <jni.h>
#include <memory>
#include "sana_session.h"
#include "nlohmann/json.hpp"
#include "mls_log.h"
#include "jni_utils.hpp"

using namespace mls;
using namespace mls::jni;
using namespace nlohmann;

extern "C" {

JNIEXPORT jlong JNICALL Java_com_alibaba_mnnllm_android_llm_SanaSession_initNative(JNIEnv* env, jobject thiz,
                                                                                   jstring resource_path,
                                                                                   jstring config_json) {
    return guarded(env, [&]() -> jlong {
        if (!resource_path) {
            return 0;
        }
        const auto path = toStdString(env, resource_path), config_text = toStdString(env, config_json);
        if (env->ExceptionCheck()) {
            return 0;
        }
        if (path.empty()) {
            return 0;
        }
        json cfg = json::parse(config_text, nullptr, false);
        if (!cfg.is_object()) {
            cfg = json::object();
        }
        const int memory_mode = readMemoryMode(cfg);
        int backend = MNN_FORWARD_OPENCL;
        if (auto it = cfg.find("backend_type"); it != cfg.end() && it->is_string()) {
            const std::string b = *it;
            if (b == "cpu") {
                backend = MNN_FORWARD_CPU;
            } else if (b == "vulkan") {
                backend = MNN_FORWARD_VULKAN;
            }
        }
        auto readInt = [&](const char* k, int fb) {
            auto it = cfg.find(k);
            return it != cfg.end() && it->is_number_integer() ? it->get<int>() : fb;
        };
        auto session = std::make_unique<SanaSession>(path, memory_mode, backend, readInt("image_width", 512),
                                                     readInt("image_height", 512), readInt("grid_size", 1));
        session->Load();
        return reinterpret_cast<jlong>(session.release());
    });
}

JNIEXPORT void JNICALL Java_com_alibaba_mnnllm_android_llm_SanaSession_releaseNative(JNIEnv* env, jobject thiz,
                                                                                     jlong instance_id) {
    delete reinterpret_cast<SanaSession*>(instance_id);
}

JNIEXPORT jobject JNICALL Java_com_alibaba_mnnllm_android_llm_SanaSession_generateNative(
    JNIEnv* env, jobject thiz, jlong instance_id, jstring prompt, jstring image_path, jstring output_path, jint steps,
    jint seed, jboolean use_cfg, jfloat cfg_scale, jobject progress_listener) {
    return guarded(env, [&]() -> jobject {
        auto* session = reinterpret_cast<SanaSession*>(instance_id);
        if (!session) {
            return errorMap(env, "Sana session is not loaded");
        }
        if (!prompt || !output_path) {
            return errorMap(env, "Sana request is missing the prompt or the output path", false);
        }
        const auto prompt_text = toStdString(env, prompt), image = toStdString(env, image_path),
                   output = toStdString(env, output_path);
        ProgressListener listener(env, progress_listener);
        if (env->ExceptionCheck()) {
            return nullptr;
        }
        const auto start = std::chrono::high_resolution_clock::now();
        bool success = false;
        try {
            success = session->Run(prompt_text, image, output, steps, seed, use_cfg, cfg_scale, [&](int progress) {
                guarded(env, [&] { listener.onProgress(std::to_string(progress)); });
            });
        } catch (const std::bad_alloc&) {
            throw;
        } catch (const std::exception& e) {
            MNN_ERROR("Sana generation failed: %s", e.what());
        } catch (...) {
            MNN_ERROR("Sana generation failed with an unknown exception");
        }
        if (env->ExceptionCheck()) {
            return nullptr;
        }
        const auto duration =
            std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::high_resolution_clock::now() - start)
                .count();
        JavaMap result(env);
        result.putLong("total_timeus", duration);
        result.putBool("success", success);
        if (!success) {
            const std::string& err = session->lastError();
            result.putBool("error", true);
            result.putString("message", err.empty() ? "Sana generation failed" : err);
            result.putBool("session_invalid", true);
        }
        return result.release();
    });
}
}
