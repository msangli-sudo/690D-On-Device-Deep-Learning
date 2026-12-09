package com.example.smartglassesproject.llm

import android.graphics.Bitmap
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.flow.flowOn
import kotlinx.coroutines.isActive
import kotlinx.coroutines.withContext

/** Timing breakdown for one model reply. All times in milliseconds. */
data class GenerationMetrics(
    val timeToFirstTokenMs: Double,
    val imageEncodeMs: Double,
    val prefillMs: Double,
    val promptTokens: Int,
    val generatedTokens: Int,
    val decodeMs: Double,
    val totalMs: Double,
    val contextUsed: Int,
    val contextSize: Int,
) {
    val prefillTokensPerSec get() = if (prefillMs > 0) promptTokens * 1000.0 / prefillMs else 0.0
    val decodeTokensPerSec get() = if (decodeMs > 0) (generatedTokens - 1).coerceAtLeast(0) * 1000.0 / decodeMs else 0.0
}

sealed interface GenerationEvent {
    data class Token(val text: String) : GenerationEvent
    data class Done(val metrics: GenerationMetrics) : GenerationEvent
}

/**
 * Kotlin wrapper over llama.cpp. All native work runs on one dedicated thread,
 * because the native session is not thread-safe.
 */
@OptIn(ExperimentalCoroutinesApi::class)
class LlamaEngine(nativeLibDir: String) {
    private val llmThread: CoroutineDispatcher = Dispatchers.IO.limitedParallelism(1)
    private var initialised = false
    private val libDir = nativeLibDir

    var hasVision = false
        private set

    suspend fun load(modelPath: String, mmprojPath: String?, nCtx: Int, nThreads: Int) = withContext(llmThread) {
        if (!initialised) {
            LlamaNative.nativeInit(libDir)
            initialised = true
        }
        val err = LlamaNative.nativeLoad(modelPath, mmprojPath ?: "", nCtx, nThreads)
        if (err != null) throw IllegalStateException(err)
        hasVision = LlamaNative.nativeHasVision()
    }

    suspend fun reset() = withContext(llmThread) { LlamaNative.nativeReset() }

    suspend fun unload() = withContext(llmThread) {
        LlamaNative.nativeUnload()
        hasVision = false
    }

    /** Streams the reply token by token. Cancelling the collector stops generation. */
    fun generate(prompt: String, image: Bitmap?, maxTokens: Int = 2048): Flow<GenerationEvent> = flow {
        val start = System.nanoTime()
        val rgb = image?.let { toRgb(it) }
        val err = LlamaNative.nativeStartTurn(prompt, rgb, image?.width ?: 0, image?.height ?: 0)
        if (err != null) throw IllegalStateException(err)

        var firstTokenAt = 0L
        var count = 0
        while (count < maxTokens && currentCoroutineContext().isActive) {
            val bytes = LlamaNative.nativeNextToken() ?: break
            count++
            if (firstTokenAt == 0L) firstTokenAt = System.nanoTime()
            if (bytes.isNotEmpty()) emit(GenerationEvent.Token(bytes.toString(Charsets.UTF_8)))
        }
        val end = System.nanoTime()
        if (firstTokenAt == 0L) firstTokenAt = end

        val s = LlamaNative.nativeStats()
        emit(
            GenerationEvent.Done(
                GenerationMetrics(
                    timeToFirstTokenMs = (firstTokenAt - start) / 1e6,
                    imageEncodeMs = s[0],
                    prefillMs = s[1],
                    promptTokens = s[2].toInt(),
                    generatedTokens = count,
                    decodeMs = (end - firstTokenAt) / 1e6,
                    totalMs = (end - start) / 1e6,
                    contextUsed = s[3].toInt(),
                    contextSize = s[4].toInt(),
                )
            )
        )
    }.flowOn(llmThread)

    private fun toRgb(bitmap: Bitmap): ByteArray {
        val src = if (bitmap.config == Bitmap.Config.ARGB_8888) bitmap
        else bitmap.copy(Bitmap.Config.ARGB_8888, false)
        val w = src.width
        val h = src.height
        val pixels = IntArray(w * h)
        src.getPixels(pixels, 0, w, 0, 0, w, h)
        val out = ByteArray(w * h * 3)
        var j = 0
        for (p in pixels) {
            out[j++] = (p shr 16 and 0xFF).toByte()
            out[j++] = (p shr 8 and 0xFF).toByte()
            out[j++] = (p and 0xFF).toByte()
        }
        return out
    }
}
