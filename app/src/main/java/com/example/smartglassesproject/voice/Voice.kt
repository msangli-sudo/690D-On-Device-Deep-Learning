package com.example.smartglassesproject.voice

import android.content.Context
import android.content.Intent
import android.os.Bundle
import android.speech.RecognitionListener
import android.speech.RecognizerIntent
import android.speech.SpeechRecognizer
import android.speech.tts.TextToSpeech
import java.util.Locale

/**
 * Phone's built-in speech-to-text. Create, call and destroy on the main thread.
 */
class SpeechInput(
    private val context: Context,
    private val onPartial: (String) -> Unit,
    private val onResult: (String) -> Unit,
    private val onError: (String) -> Unit,
    private val onEnd: () -> Unit,
) {
    private var recognizer: SpeechRecognizer? = null

    val isAvailable get() = SpeechRecognizer.isRecognitionAvailable(context)

    fun start() {
        if (!isAvailable) {
            onError("Speech recognition is not available on this phone")
            onEnd()
            return
        }
        val r = recognizer ?: SpeechRecognizer.createSpeechRecognizer(context).also {
            it.setRecognitionListener(listener)
            recognizer = it
        }
        val intent = Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH).apply {
            putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL, RecognizerIntent.LANGUAGE_MODEL_FREE_FORM)
            putExtra(RecognizerIntent.EXTRA_LANGUAGE, Locale.getDefault().toLanguageTag())
            putExtra(RecognizerIntent.EXTRA_PARTIAL_RESULTS, true)
            putExtra(RecognizerIntent.EXTRA_MAX_RESULTS, 1)
        }
        r.startListening(intent)
    }

    fun stop() {
        recognizer?.stopListening()
    }

    fun destroy() {
        recognizer?.destroy()
        recognizer = null
    }

    private val listener = object : RecognitionListener {
        override fun onReadyForSpeech(params: Bundle?) {}
        override fun onBeginningOfSpeech() {}
        override fun onRmsChanged(rmsdB: Float) {}
        override fun onBufferReceived(buffer: ByteArray?) {}
        override fun onEndOfSpeech() {}
        override fun onEvent(eventType: Int, params: Bundle?) {}

        override fun onPartialResults(partialResults: Bundle?) {
            firstText(partialResults)?.let(onPartial)
        }

        override fun onResults(results: Bundle?) {
            val text = firstText(results)
            onEnd()
            if (text.isNullOrBlank()) onError("Didn't catch that") else onResult(text)
        }

        override fun onError(error: Int) {
            onEnd()
            onError(
                when (error) {
                    SpeechRecognizer.ERROR_NO_MATCH, SpeechRecognizer.ERROR_SPEECH_TIMEOUT -> "Didn't catch that"
                    SpeechRecognizer.ERROR_INSUFFICIENT_PERMISSIONS -> "Microphone permission needed"
                    SpeechRecognizer.ERROR_NETWORK, SpeechRecognizer.ERROR_NETWORK_TIMEOUT -> "Speech recognition network error"
                    SpeechRecognizer.ERROR_RECOGNIZER_BUSY -> "Speech recognizer busy, try again"
                    else -> "Speech recognition error ($error)"
                }
            )
        }
    }

    private fun firstText(b: Bundle?) =
        b?.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION)?.firstOrNull()
}

/** Phone's built-in text-to-speech. */
class SpeechOutput(context: Context) {
    private var ready = false
    private val pending = mutableListOf<String>()
    private var nextId = 0
    private val tts: TextToSpeech = TextToSpeech(context.applicationContext) { status ->
        ready = status == TextToSpeech.SUCCESS
        if (ready) {
            tts.language = Locale.getDefault()
            pending.forEach(::enqueue)
        }
        pending.clear()
    }

    /** Stops anything playing and speaks [text]. */
    fun say(text: String) {
        stop()
        enqueue(text)
    }

    /** Speaks [text] after whatever is already queued. */
    fun enqueue(text: String) {
        val clean = text.replace(Regex("[*#`_]+"), " ").trim()
        if (clean.isEmpty()) return
        if (!ready) {
            pending += clean
            return
        }
        tts.speak(clean, TextToSpeech.QUEUE_ADD, null, "utt-${nextId++}")
    }

    fun stop() {
        pending.clear()
        if (ready) tts.stop()
    }

    fun shutdown() {
        tts.stop()
        tts.shutdown()
    }
}

/**
 * Collects streamed tokens and hands back whole sentences, so speech can
 * start before the VLM has finished generating.
 */
class SentenceChunker {
    private val buf = StringBuilder()

    fun add(token: String): List<String> {
        buf.append(token)
        val out = mutableListOf<String>()
        while (true) {
            val i = buf.indexOfFirst { it == '.' || it == '!' || it == '?' || it == '\n' }
            if (i < 0) break
            // Wait for the char after '.' so "3.5" or "e.g." mid-token isn't split early.
            if (i == buf.lastIndex && buf[i] != '\n') break
            out += buf.substring(0, i + 1)
            buf.delete(0, i + 1)
        }
        return out.filter { it.isNotBlank() }
    }

    fun flush(): String = buf.toString().also { buf.clear() }
}
