#include <memory>
#include <functional>
#include <mutex>
#include <unordered_set>
#include "tts_service.hpp"
#include <jni.h>

namespace {
std::mutex &ttsMutex() {
    static std::mutex mutex;
    return mutex;
}

std::unordered_set<TaoAvatar::TTSService *> &liveServices() {
    static std::unordered_set<TaoAvatar::TTSService *> services;
    return services;
}
} // namespace

extern "C" {

JNIEXPORT jlong JNICALL
Java_com_taobao_meta_avatar_tts_TtsService_nativeCreateTTS(JNIEnv *env, jobject thiz, jstring language) {
    std::unique_lock<std::mutex> lock(ttsMutex());
    auto languageCStr = env->GetStringUTFChars(language, nullptr);
    auto *service = new TaoAvatar::TTSService(languageCStr ? languageCStr : "");
    if (languageCStr != nullptr) {
        env->ReleaseStringUTFChars(language, languageCStr);
    }
    liveServices().insert(service);
    return reinterpret_cast<jlong>(service);
}

JNIEXPORT void JNICALL
Java_com_taobao_meta_avatar_tts_TtsService_nativeDestroy(JNIEnv *env, jobject thiz, jlong nativePtr) {
    std::unique_lock<std::mutex> lock(ttsMutex());
    auto *ttsService = reinterpret_cast<TaoAvatar::TTSService *>(nativePtr);
    if (ttsService != nullptr && liveServices().erase(ttsService) > 0) {
        delete ttsService;
    }
}

JNIEXPORT jboolean JNICALL
Java_com_taobao_meta_avatar_tts_TtsService_nativeLoadResourcesFromFile(JNIEnv *env,
                                                                       jobject thiz,
                                                                       jlong nativePtr,
                                                                       jstring resourceDir,
                                                                       jstring modelName,
                                                                       jstring cacheDir) {
    std::unique_lock<std::mutex> lock(ttsMutex());
    auto *ttsService = reinterpret_cast<TaoAvatar::TTSService *>(nativePtr);
    if (ttsService == nullptr || liveServices().count(ttsService) == 0) {
        return JNI_FALSE;
    }
    const char *resourceDirCStr = env->GetStringUTFChars(resourceDir, nullptr);
    const char *modelNameCStr = env->GetStringUTFChars(modelName, nullptr);
    const char *cacheDirCStr = env->GetStringUTFChars(cacheDir, nullptr);
    bool result = false;
    if (resourceDirCStr != nullptr && modelNameCStr != nullptr && cacheDirCStr != nullptr) {
        result = ttsService->LoadTtsResources(resourceDirCStr, modelNameCStr, cacheDirCStr);
    }
    if (modelNameCStr != nullptr) {
        env->ReleaseStringUTFChars(modelName, modelNameCStr);
    }
    if (resourceDirCStr != nullptr) {
        env->ReleaseStringUTFChars(resourceDir, resourceDirCStr);
    }
    if (cacheDirCStr != nullptr) {
        env->ReleaseStringUTFChars(cacheDir, cacheDirCStr);
    }
    return result ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jshortArray JNICALL
Java_com_taobao_meta_avatar_tts_TtsService_nativeProcess(JNIEnv *env, jobject thiz, jlong nativePtr,
                                                         jstring text, jint id) {
    std::unique_lock<std::mutex> lock(ttsMutex());
    auto *ttsService = reinterpret_cast<TaoAvatar::TTSService *>(nativePtr);
    if (ttsService == nullptr || liveServices().count(ttsService) == 0) {
        return env->NewShortArray(0);
    }
    const char *textCStr = env->GetStringUTFChars(text, nullptr);
    if (textCStr == nullptr) {
        return env->NewShortArray(0);
    }
    std::vector<int16_t> samples = ttsService->Process(textCStr, id);
    jshortArray samplesArray = env->NewShortArray(samples.size());
    if (samplesArray != nullptr && !samples.empty()) {
        env->SetShortArrayRegion(samplesArray, 0, samples.size(), samples.data());
    }
    env->ReleaseStringUTFChars(text, textCStr);
    return samplesArray;
}

JNIEXPORT void JNICALL
Java_com_taobao_meta_avatar_tts_TtsService_nativeSetCurrentIndex(JNIEnv *env, jobject thiz,
                                                                 jlong tts_service_native,
                                                                 jint index) {
    std::unique_lock<std::mutex> lock(ttsMutex());
    auto *tts_service = reinterpret_cast<TaoAvatar::TTSService *>(tts_service_native);
    if (tts_service != nullptr && liveServices().count(tts_service) > 0) {
        tts_service->SetIndex(index);
    }
}

JNIEXPORT void JNICALL
Java_com_taobao_meta_avatar_tts_TtsService_nativeSetSpeakerId(JNIEnv *env, jobject thiz,
                                                                 jlong nativePtr,
                                                                 jstring speakerId) {
    std::unique_lock<std::mutex> lock(ttsMutex());
    auto *ttsService = reinterpret_cast<TaoAvatar::TTSService *>(nativePtr);
    if (ttsService == nullptr || liveServices().count(ttsService) == 0) {
        return;
    }
    const char *speakerIdCStr = env->GetStringUTFChars(speakerId, nullptr);
    if (speakerIdCStr != nullptr) {
        ttsService->SetSpeakerId(speakerIdCStr);
        env->ReleaseStringUTFChars(speakerId, speakerIdCStr);
    }
}

}