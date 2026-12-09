package com.example.smartglassesproject.llm

/** Raw JNI bindings to llm_jni.cpp. Every call must happen on the same thread. */
internal object LlamaNative {
    init {
        System.loadLibrary("gemmachat")
    }

    external fun nativeInit(nativeLibDir: String)
    external fun nativeLoad(modelPath: String, mmprojPath: String, nCtx: Int, nThreads: Int): String?
    external fun nativeHasVision(): Boolean
    external fun nativeSetSampling(temp: Float, topK: Int, topP: Float)
    external fun nativeReset()
    external fun nativeStartTurn(text: String, rgb: ByteArray?, width: Int, height: Int): String?
    external fun nativeNextToken(): ByteArray?
    external fun nativeStats(): DoubleArray
    external fun nativeUnload()
}
