# Keep line numbers, source names, generics, and annotations for crash deobfuscation and serialization.
-keepattributes SourceFile,LineNumberTable,Signature,InnerClasses,EnclosingMethod,*Annotation*

# Preserve JNI native entry points and descriptors.
-keepclasseswithmembernames,includedescriptorclasses class * {
    native <methods>;
}

# App, framework, JNI callback, and serialized model packages.
-keep class com.alibaba.mnnllm.android.llm.** { *; }
-keep class com.alibaba.mnnllm.android.MNN { *; }
-keep class com.alibaba.mnnllm.android.benchmark.** { *; }
-keep class com.alibaba.mnnllm.android.utils.CrashReportContext { *; }
-keep class com.alibaba.mnnllm.android.modelmarket.** { *; }
-keep class com.alibaba.mnnllm.android.chat.model.** { *; }
-keep class com.alibaba.mnnllm.android.modelsettings.ModelConfig { *; }
-keep class com.alibaba.mnnllm.android.modelsettings.Jinja* { *; }
-keep class com.alibaba.mnnllm.android.modelist.ModelListManager$ModelItemCacheDTO { *; }
-keep class com.alibaba.mnnllm.android.modelist.ModelListManager$ModelListCache { *; }
-keep class com.alibaba.mnnllm.android.utils.FileSplitter$SplitInfo { *; }
-keep class com.alibaba.mnnllm.android.utils.FileSplitter$ChunkInfo { *; }
-keep class com.alibaba.mnnllm.android.chat.agent.AgentMemory* { *; }
-keep class com.alibaba.mnnllm.android.update.** { *; }
-keep class com.alibaba.mnnllm.api.openai.** { *; }
-keep class com.alibaba.mls.api.** { *; }
-keep class com.k2fsa.sherpa.mnn.** { *; }
-keep class com.taobao.meta.avatar.tts.** { *; }
-keep class com.alibaba.mnn.tts.** { *; }

# Keep JNI listener methods resolved via GetMethodID on app classes.
-keepclassmembers class com.alibaba.mnnllm.** {
    public boolean onProgress(java.lang.String);
    public boolean onAudioData(float[], boolean);
    public void onProgress(com.alibaba.mnnllm.android.benchmark.BenchmarkProgress);
    public void onBenchmarkError(int, java.lang.String);
}

# Keep XML android:onClick handlers declared on Activities.
-keepclassmembers class * extends android.app.Activity {
    public void *(android.view.View);
}

# SpinKit instantiates sprite classes by reflection.
-keep class com.github.ybq.android.spinkit.** { *; }

# kotlinx.serialization generated companions and serializers.
-keepclassmembers class * {
    @kotlinx.serialization.Serializable *;
}
-if @kotlinx.serialization.Serializable class **
-keepclassmembers class <1> {
    static <1>$Companion Companion;
}
-if @kotlinx.serialization.Serializable class ** {
    static **$* *;
}
-keepclassmembers class <2>$<3> {
    kotlinx.serialization.KSerializer serializer(...);
}

# Retrofit 2.9.0 and Gson 2.10.1 R8 full-mode generic signature rules.
-keep,allowobfuscation,allowshrinking interface retrofit2.Call
-keep,allowobfuscation,allowshrinking class retrofit2.Response
-keep,allowobfuscation,allowshrinking class kotlin.coroutines.Continuation
-keep,allowobfuscation,allowshrinking class com.google.gson.reflect.TypeToken
-keep,allowobfuscation,allowshrinking class * extends com.google.gson.reflect.TypeToken
-keep,allowobfuscation,allowshrinking class com.google.gson.JsonElement
-keepclassmembers,allowobfuscation,allowshrinking class * {
    @com.google.gson.annotations.SerializedName <fields>;
    @com.google.gson.annotations.Expose <fields>;
    @com.google.gson.annotations.JsonAdapter <fields>;
}
-if class * {
    @com.google.gson.annotations.SerializedName <fields>;
}
-keepclassmembers,allowobfuscation,allowshrinking class <1> {
    <init>();
}
-keepattributes RuntimeVisibleAnnotations,RuntimeVisibleParameterAnnotations,AnnotationDefault

# Optional desktop/JVM-only classes referenced by Netty and Ktor on Android.
-dontwarn io.netty.internal.tcnative.AsyncSSLPrivateKeyMethod
-dontwarn io.netty.internal.tcnative.AsyncTask
-dontwarn io.netty.internal.tcnative.Buffer
-dontwarn io.netty.internal.tcnative.CertificateCallback
-dontwarn io.netty.internal.tcnative.CertificateCompressionAlgo
-dontwarn io.netty.internal.tcnative.CertificateVerifier
-dontwarn io.netty.internal.tcnative.Library
-dontwarn io.netty.internal.tcnative.SSL
-dontwarn io.netty.internal.tcnative.SSLContext
-dontwarn io.netty.internal.tcnative.SSLPrivateKeyMethod
-dontwarn io.netty.internal.tcnative.SSLSessionCache
-dontwarn io.netty.internal.tcnative.SessionTicketKey
-dontwarn io.netty.internal.tcnative.SniHostNameMatcher
-dontwarn java.lang.management.ManagementFactory
-dontwarn java.lang.management.RuntimeMXBean
-dontwarn org.apache.log4j.Level
-dontwarn org.apache.log4j.Logger
-dontwarn org.apache.log4j.Priority
-dontwarn org.apache.logging.log4j.Level
-dontwarn org.apache.logging.log4j.LogManager
-dontwarn org.apache.logging.log4j.Logger
-dontwarn org.apache.logging.log4j.message.MessageFactory
-dontwarn org.apache.logging.log4j.spi.ExtendedLogger
-dontwarn org.apache.logging.log4j.spi.ExtendedLoggerWrapper
-dontwarn org.eclipse.jetty.npn.NextProtoNego$ClientProvider
-dontwarn org.eclipse.jetty.npn.NextProtoNego$Provider
-dontwarn org.eclipse.jetty.npn.NextProtoNego$ServerProvider
-dontwarn org.eclipse.jetty.npn.NextProtoNego
-dontwarn reactor.blockhound.integration.BlockHoundIntegration
