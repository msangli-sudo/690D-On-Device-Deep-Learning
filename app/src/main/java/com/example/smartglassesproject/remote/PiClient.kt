package com.example.smartglassesproject.remote

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.util.Base64
import android.util.Log
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import org.json.JSONArray
import org.json.JSONObject
import java.io.IOException
import java.net.HttpURLConnection
import java.net.URL
import kotlin.math.max

/** What the Pi's small model answered. */
sealed interface SmallModelResult {
    /** A final answer to speak. */
    data class Answer(val text: String) : SmallModelResult

    /**
     * The small model can't answer ("status": "reroute", "branch": "BIG"): ask the VLM.
     * [imageB64] is the frame the Pi captured for this question (same bytes as /frame.jpg).
     */
    data class Reroute(val reason: String?, val imageB64: String?) : SmallModelResult
}

/**
 * Talks to the Raspberry Pi server.
 *
 *   POST {baseUrl}/small_model   {"text": "..."}
 *        -> {"status": "answered", "answer": "...", "branch": "SMALL", ...}
 *        -> {"status": "reroute",  "answer": null,  "branch": "BIG", "reason": "...", "image_b64": "<jpeg>", ...}
 *   GET  {baseUrl}/frame.jpg                      -> JPEG frame the Pi captured for the previous question
 *
 * Plain http:// only works because the manifest sets usesCleartextTraffic="true".
 */
class PiClient(
    private val baseUrl: String,
    private val imagePath: String,
    private val connectTimeoutMs: Int = 5_000,
    private val readTimeoutMs: Int = 60_000,
) {
    suspend fun querySmallModel(text: String): SmallModelResult = withContext(Dispatchers.IO) {
        val body = JSONObject().put("text", text).toString().toByteArray(Charsets.UTF_8)
        val conn = open(url("/small_model"), "POST").apply {
            doOutput = true
            setRequestProperty("Content-Type", "application/json")
            setRequestProperty("Accept", "application/json")
            setFixedLengthStreamingMode(body.size)
        }
        try {
            conn.outputStream.use { it.write(body) }
            val raw = readBody(conn).toString(Charsets.UTF_8)
            parseSmallModel(raw).also {
                Log.d(TAG, "small_model \"$text\" -> " + when (it) {
                    is SmallModelResult.Answer -> "answer \"${it.text}\""
                    is SmallModelResult.Reroute -> "reroute (${it.reason}), embedded image ${it.imageB64?.length ?: 0} chars"
                })
            }
        } finally {
            conn.disconnect()
        }
    }

    /** Decodes the frame embedded in a reroute reply, or null if absent / undecodable. */
    fun decodeEmbedded(imageB64: String?, maxSide: Int = 1024): Bitmap? {
        if (imageB64.isNullOrBlank()) return null
        return runCatching {
            val bytes = Base64.decode(imageB64.substringAfter("base64,"), Base64.DEFAULT)
            decode(bytes, maxSide)
        }.onFailure { Log.w(TAG, "embedded image_b64 could not be decoded", it) }.getOrNull()
    }

    /** Fetches the frame for the previous question, downsized to at most [maxSide] px on the long side. */
    suspend fun fetchImage(maxSide: Int = 1024): Bitmap = withContext(Dispatchers.IO) {
        val conn = open(url(imagePath), "GET").apply {
            setRequestProperty("Accept", "image/jpeg, image/*, application/json")
            // Never reuse an older frame: it must be the one for the question just asked.
            useCaches = false
            setRequestProperty("Cache-Control", "no-cache")
        }
        try {
            val bytes = readBody(conn)
            val type = conn.contentType.orEmpty().lowercase()
            val imageBytes = if (type.startsWith("image/") || !looksLikeJson(bytes)) bytes else imageFromJson(bytes)
            Log.d(TAG, "GET $imagePath -> $type, ${bytes.size} bytes")
            decode(imageBytes, maxSide) ?: throw IOException("Image from Pi could not be decoded ($type, ${bytes.size} bytes)")
        } finally {
            conn.disconnect()
        }
    }

    private fun url(path: String): URL {
        val base = baseUrl.trim().trimEnd('/').let { if ("://" in it) it else "http://$it" }
        val p = path.trim().let { if (it.startsWith("/")) it else "/$it" }
        return URL(base + p)
    }

    private fun open(url: URL, method: String) = (url.openConnection() as HttpURLConnection).apply {
        requestMethod = method
        connectTimeout = connectTimeoutMs
        readTimeout = readTimeoutMs
    }

    private fun readBody(conn: HttpURLConnection): ByteArray {
        val code = conn.responseCode
        if (code !in 200..299) {
            val err = conn.errorStream?.use { it.readBytes().toString(Charsets.UTF_8) }.orEmpty()
            throw IOException("Pi returned HTTP $code ${err.take(200)}".trim())
        }
        return conn.inputStream.use { it.readBytes() }
    }

    private fun looksLikeJson(bytes: ByteArray): Boolean {
        val first = bytes.firstOrNull { !it.toInt().toChar().isWhitespace() }?.toInt()?.toChar()
        return first == '{' || first == '"'
    }

    /** Accepts {"image": "<base64>"} style replies, with or without a data: URL prefix. */
    private fun imageFromJson(bytes: ByteArray): ByteArray {
        val text = bytes.toString(Charsets.UTF_8).trim()
        val b64 = if (text.startsWith("{")) {
            val obj = JSONObject(text)
            IMAGE_KEYS.firstNotNullOfOrNull { k -> obj.optString(k).takeIf { it.isNotBlank() } }
                ?: throw IOException("Pi image JSON has none of the keys $IMAGE_KEYS")
        } else {
            text.trim('"')
        }
        return Base64.decode(b64.substringAfter("base64,"), Base64.DEFAULT)
    }

    private fun decode(bytes: ByteArray, maxSide: Int): Bitmap? {
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        BitmapFactory.decodeByteArray(bytes, 0, bytes.size, bounds)
        if (bounds.outWidth <= 0) return null
        var sample = 1
        while (max(bounds.outWidth, bounds.outHeight) / (sample * 2) >= maxSide) sample *= 2
        return BitmapFactory.decodeByteArray(bytes, 0, bytes.size, BitmapFactory.Options().apply { inSampleSize = sample })
    }

    companion object {
        private val ANSWER_KEYS = listOf("response", "result", "answer", "output", "reply", "text", "message")
        private const val TAG = "PiClient"
        private val IMAGE_KEYS = listOf("image", "image_b64", "image_base64", "data", "frame")

        /**
         * Pi reply: {"status": "answered" | "reroute", "answer", "branch": "SMALL" | "BIG",
         * "reason", "image_b64", ...}. Plain-text / JSON-string replies are still
         * accepted, where the word "reroute" means "use the VLM".
         */
        fun parseSmallModel(raw: String): SmallModelResult {
            val body = raw.trim()
            if (body.startsWith("{")) {
                val obj = JSONObject(body)
                val status = obj.optStringOrNull("status")?.lowercase()
                val branch = obj.optStringOrNull("branch")?.uppercase()
                val reason = obj.optStringOrNull("reason")
                val answer = ANSWER_KEYS.firstNotNullOfOrNull { k -> obj.opt(k)?.let(::stringify) }?.trim()
                val reroute = status == "reroute" || branch == "BIG" || obj.optBoolean("reroute", false) ||
                    (answer != null && isReroute(answer))
                if (reroute) return SmallModelResult.Reroute(reason, obj.optStringOrNull("image_b64"))
                if (answer.isNullOrEmpty()) {
                    // e.g. an error status: never read raw JSON (with a base64 image) aloud.
                    throw IOException("Pi gave no answer (status=${status ?: "?"}${reason?.let { ", $it" } ?: ""})")
                }
                return SmallModelResult.Answer(answer)
            }
            val answer = if (body.startsWith("\"")) {
                runCatching { JSONArray("[$body]").getString(0) }.getOrDefault(body).trim()
            } else body
            if (answer.isEmpty()) throw IOException("Pi gave an empty answer")
            return if (isReroute(answer)) SmallModelResult.Reroute(null, null) else SmallModelResult.Answer(answer)
        }

        private fun JSONObject.optStringOrNull(key: String): String? =
            opt(key)?.takeUnless { it == JSONObject.NULL }?.toString()?.takeIf { it.isNotBlank() }

        private fun stringify(v: Any): String? = when (v) {
            JSONObject.NULL -> null
            is JSONObject -> ANSWER_KEYS.firstNotNullOfOrNull { k -> v.opt(k)?.let(::stringify) }
            else -> v.toString()
        }

        private fun isReroute(answer: String): Boolean {
            val a = answer.lowercase().trim().trim('"', '\'', '.', '!', ' ', '[', ']', '<', '>')
            return a == "reroute" || a.startsWith("reroute") || Regex("\\breroute\\b").containsMatchIn(a) && a.length < 40
        }
    }
}
