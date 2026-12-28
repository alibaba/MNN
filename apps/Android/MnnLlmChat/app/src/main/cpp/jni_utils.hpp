#pragma once
#include <jni.h>
#include <cerrno>
#include <cstdlib>
#include <exception>
#include <limits>
#include <new>
#include <utility>
#include <vector>
#include "context_budget.hpp"
namespace mls {
namespace jni {
template <typename T>
class LocalRef {
public:
    LocalRef(JNIEnv* env, T value) : env_(env), value_(value) {}
    ~LocalRef() {
        if (value_) {
            env_->DeleteLocalRef(value_);
        }
    }
    LocalRef(const LocalRef&) = delete;
    LocalRef& operator=(const LocalRef&) = delete;
    T get() const { return value_; }
    T release() { return std::exchange(value_, nullptr); }

private:
    JNIEnv* env_;
    T value_;
};
inline void throwException(JNIEnv* env, const char* type, const char* message) {
    if (env->ExceptionCheck()) {
        return;
    }
    LocalRef<jclass> cls(env, env->FindClass(type));
    if (cls.get() && !env->ExceptionCheck()) {
        env->ThrowNew(cls.get(), message);
    }
}
template <typename F>
auto guarded(JNIEnv* env, F&& op) -> decltype(op()) {
    using Result = decltype(op());
    if (env->ExceptionCheck()) {
        return Result();
    }
    try {
        return op();
    } catch (const std::bad_alloc&) {
        throwException(env, "java/lang/OutOfMemoryError", "Native allocation failed");
    } catch (const std::exception&) {
        throwException(env, "java/lang/IllegalStateException", "Native operation failed");
    } catch (...) {
        throwException(env, "java/lang/IllegalStateException", "Unknown native failure");
    }
    return Result();
}
inline int parseIntSafe(const std::string& text, int fallback = 0) {
    if (text.empty()) {
        return fallback;
    }
    char* end = nullptr;
    errno = 0;
    const long v = std::strtol(text.c_str(), &end, 10);
    return (errno || end == text.c_str() || *end || v < std::numeric_limits<int>::min() ||
            v > std::numeric_limits<int>::max())
               ? fallback
               : static_cast<int>(v);
}
template <typename Json>
inline int readMemoryMode(const Json& cfg) {
    if (!cfg.is_object()) {
        return 0;
    }
    auto it = cfg.find("diffusion_memory_mode");
    if (it == cfg.end()) {
        return 0;
    }
    return it->is_number_integer() ? it->template get<int>()
                                   : (it->is_string() ? parseIntSafe(it->template get<std::string>()) : 0);
}
inline jstring newJString(JNIEnv* env, const std::string& utf8) {
    if (env->ExceptionCheck()) {
        return nullptr;
    }
    const std::u16string utf16 = context::utf8ToUtf16(utf8);
    return env->NewString(reinterpret_cast<const jchar*>(utf16.data()), static_cast<jsize>(utf16.size()));
}
inline std::string toStdString(JNIEnv* env, jstring value) {
    if (!value || env->ExceptionCheck()) {
        return {};
    }
    const jsize length = env->GetStringLength(value);
    const jchar* chars = env->ExceptionCheck() ? nullptr : env->GetStringChars(value, nullptr);
    if (!chars) {
        return {};
    }
    struct Guard {
        JNIEnv* e;
        jstring v;
        const jchar* c;
        ~Guard() { e->ReleaseStringChars(v, c); }
    } g{env, value, chars};
    return context::utf16ToUtf8(reinterpret_cast<const char16_t*>(chars), static_cast<size_t>(length));
}
inline bool readStringList(JNIEnv* env, jobject list, std::vector<std::string>& out) {
    if (!list) {
        return true;
    }
    LocalRef<jclass> cls(env, env->GetObjectClass(list));
    jmethodID sizeM = cls.get() && !env->ExceptionCheck() ? env->GetMethodID(cls.get(), "size", "()I") : nullptr;
    jmethodID getM =
        sizeM && !env->ExceptionCheck() ? env->GetMethodID(cls.get(), "get", "(I)Ljava/lang/Object;") : nullptr;
    if (!getM || env->ExceptionCheck()) {
        return false;
    }
    const jint size = env->CallIntMethod(list, sizeM);
    if (env->ExceptionCheck()) {
        return false;
    }
    out.reserve(out.size() + static_cast<size_t>(std::max<jint>(0, size)));
    for (jint i = 0; i < size; ++i) {
        LocalRef<jstring> item(env, static_cast<jstring>(env->CallObjectMethod(list, getM, i)));
        auto text = toStdString(env, item.get());
        if (env->ExceptionCheck()) {
            return false;
        }
        out.emplace_back(std::move(text));
    }
    return true;
}
class JavaMap {
public:
    explicit JavaMap(JNIEnv* env) : env_(env) {
        if (env_->ExceptionCheck()) {
            return;
        }
        LocalRef<jclass> cls(env_, env_->FindClass("java/util/HashMap"));
        jmethodID ctor = cls.get() && !env_->ExceptionCheck() ? env_->GetMethodID(cls.get(), "<init>", "()V") : nullptr;
        put_ = ctor && !env_->ExceptionCheck()
                   ? env_->GetMethodID(cls.get(), "put", "(Ljava/lang/Object;Ljava/lang/Object;)Ljava/lang/Object;")
                   : nullptr;
        if (put_ && !env_->ExceptionCheck()) {
            map_ = env_->NewObject(cls.get(), ctor);
        }
    }
    ~JavaMap() {
        if (map_) {
            env_->DeleteLocalRef(map_);
        }
    }
    JavaMap(const JavaMap&) = delete;
    JavaMap& operator=(const JavaMap&) = delete;
    void putLong(const char* k, int64_t v) { putBoxed(k, "java/lang/Long", "(J)V", static_cast<jlong>(v)); }
    void putBool(const char* k, bool v) { putBoxed(k, "java/lang/Boolean", "(Z)V", static_cast<jboolean>(v)); }
    void putString(const char* k, const std::string& v) {
        if (ready()) {
            put(k, newJString(env_, v));
        }
    }
    jobject release() { return ready() ? std::exchange(map_, nullptr) : nullptr; }

private:
    bool ready() const { return !env_->ExceptionCheck() && map_ && put_; }
    template <typename Arg>
    void putBoxed(const char* k, const char* clsName, const char* sig, Arg v) {
        if (!ready()) {
            return;
        }
        LocalRef<jclass> cls(env_, env_->FindClass(clsName));
        jmethodID ctor = cls.get() && !env_->ExceptionCheck() ? env_->GetMethodID(cls.get(), "<init>", sig) : nullptr;
        if (ctor && !env_->ExceptionCheck()) {
            put(k, env_->NewObject(cls.get(), ctor, v));
        }
    }
    void put(const char* k, jobject v) {
        LocalRef<jobject> boxed(env_, v);
        if (!ready() || !v) {
            return;
        }
        LocalRef<jstring> jk(env_, env_->NewStringUTF(k));
        if (jk.get() && !env_->ExceptionCheck()) {
            LocalRef<jobject> prev(env_, env_->CallObjectMethod(map_, put_, jk.get(), v));
        }
    }
    JNIEnv* env_;
    jobject map_ = nullptr;
    jmethodID put_ = nullptr;
};
inline jobject errorMap(JNIEnv* env, const std::string& message, bool invalid = true) {
    if (env->ExceptionCheck()) {
        return nullptr;
    }
    JavaMap r(env);
    r.putBool("error", true);
    r.putString("message", message);
    if (invalid) {
        r.putBool("session_invalid", true);
    }
    return r.release();
}
class ProgressListener {
public:
    ProgressListener(JNIEnv* env, jobject listener) : env_(env), listener_(listener) {
        if (!listener_ || env_->ExceptionCheck()) {
            return;
        }
        LocalRef<jclass> cls(env_, env_->GetObjectClass(listener_));
        if (cls.get() && !env_->ExceptionCheck()) {
            method_ = env_->GetMethodID(cls.get(), "onProgress", "(Ljava/lang/String;)Z");
        }
    }
    bool onProgress(const std::string& text, bool end = false) const {
        if (env_->ExceptionCheck()) {
            return true;
        }
        if (!listener_ || !method_) {
            return false;
        }
        LocalRef<jstring> value(env_, end ? nullptr : newJString(env_, text));
        if (env_->ExceptionCheck() || (!end && !value.get())) {
            return true;
        }
        return env_->CallBooleanMethod(listener_, method_, value.get()) == JNI_TRUE || env_->ExceptionCheck();
    }

private:
    JNIEnv* env_;
    jobject listener_;
    jmethodID method_ = nullptr;
};
} // namespace jni
} // namespace mls
