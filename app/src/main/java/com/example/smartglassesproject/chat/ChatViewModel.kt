package com.example.smartglassesproject.chat

import android.app.Application
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.ImageDecoder
import android.net.Uri
import android.os.Build
import android.provider.OpenableColumns
import android.util.Log
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.example.smartglassesproject.llm.GenerationEvent
import com.example.smartglassesproject.llm.GenerationMetrics
import com.example.smartglassesproject.llm.GgufInspector
import com.example.smartglassesproject.llm.GgufKind
import com.example.smartglassesproject.llm.LlamaEngine
import com.example.smartglassesproject.remote.PiClient
import com.example.smartglassesproject.remote.SmallModelResult
import com.example.smartglassesproject.voice.SentenceChunker
import com.example.smartglassesproject.voice.SpeechInput
import com.example.smartglassesproject.voice.SpeechOutput
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withContext
import java.io.File
import kotlin.math.max

enum class Role { User, Model }

class ChatMessage(
    val id: Long,
    val role: Role,
    text: String = "",
    image: Bitmap? = null,
) {
    var image by mutableStateOf(image)
    /** Which model produced this reply, e.g. "Pi small model" or "Local VLM". */
    var source by mutableStateOf<String?>(null)
    /** Progress note shown while waiting, e.g. "Fetching image from Pi...". */
    var status by mutableStateOf<String?>(null)
    var text by mutableStateOf(text)
    var streaming by mutableStateOf(false)
    var metrics by mutableStateOf<GenerationMetrics?>(null)
    var error by mutableStateOf<String?>(null)
}

/** A .gguf file inside the app's model folder. */
data class ModelFile(val displayName: String, val path: String)

/** Progress of copying a picked file into the app's model folder. */
data class ImportProgress(val name: String, val copiedBytes: Long, val totalBytes: Long) {
    val fraction get() = if (totalBytes > 0) copiedBytes.toFloat() / totalBytes else 0f
}

sealed interface LoadState {
    data object NotLoaded : LoadState
    data object Loading : LoadState
    data class Ready(val loadMs: Long, val vision: Boolean) : LoadState
    data class Failed(val message: String) : LoadState
}

class ChatViewModel(app: Application) : AndroidViewModel(app) {
    private val engine = LlamaEngine(app.applicationInfo.nativeLibraryDir)
    private var nextId = 0L
    private var generationJob: Job? = null
    private var importJob: Job? = null

    val messages = mutableStateListOf<ChatMessage>()
    var loadState by mutableStateOf<LoadState>(LoadState.NotLoaded)
        private set
    var modelFile by mutableStateOf<ModelFile?>(null)
        private set
    var mmprojFile by mutableStateOf<ModelFile?>(null)
        private set
    var pendingImage by mutableStateOf<Bitmap?>(null)
        private set
    var isGenerating by mutableStateOf(false)
        private set

    /** Status line about picked / scanned files. */
    var fileMessage by mutableStateOf<String?>(null)
        private set
    var importProgress by mutableStateOf<ImportProgress?>(null)
        private set

    // --- Pi server settings (the Pi's IP changes between networks, so it is editable) ---
    private val piPrefs = app.getSharedPreferences("pi", 0)
    var piBaseUrl by mutableStateOf(piPrefs.getString("baseUrl", DEFAULT_PI_URL) ?: DEFAULT_PI_URL)
        private set
    var piImagePath by mutableStateOf(
        // "/image" was a placeholder before the Pi's real endpoint was known.
        piPrefs.getString("imagePath", null)?.takeUnless { it == "/image" } ?: DEFAULT_IMAGE_PATH
    )
        private set
    var speakReplies by mutableStateOf(piPrefs.getBoolean("speak", true))
        private set

    fun updatePiSettings(baseUrl: String, imagePath: String, speak: Boolean) {
        piBaseUrl = baseUrl.trim().ifEmpty { DEFAULT_PI_URL }
        piImagePath = imagePath.trim().ifEmpty { DEFAULT_IMAGE_PATH }
        speakReplies = speak
        if (!speak) speech.stop()
        piPrefs.edit()
            .putString("baseUrl", piBaseUrl)
            .putString("imagePath", piImagePath)
            .putBoolean("speak", speak)
            .apply()
    }

    // --- Voice: phone speech-to-text in, text-to-speech out ---
    private val speech = SpeechOutput(app)
    var isListening by mutableStateOf(false)
        private set
    /** Words recognised so far while listening. */
    var partialSpeech by mutableStateOf("")
        private set
    var voiceMessage by mutableStateOf<String?>(null)
        private set
    private val speechInput = SpeechInput(
        app,
        onPartial = { partialSpeech = it },
        onResult = { text -> partialSpeech = ""; send(text) },
        onError = { msg -> voiceMessage = msg; partialSpeech = "" },
        onEnd = { isListening = false },
    )

    fun startListening() {
        if (isListening) return
        stopGeneration()
        speech.stop()
        voiceMessage = null
        partialSpeech = ""
        isListening = true
        speechInput.start()
    }

    fun stopListening() {
        speechInput.stop()
    }

    fun onMicPermissionDenied() {
        voiceMessage = "Microphone permission is needed for voice input"
    }

    /**
     * Models always load from this folder. Picked files are copied here once,
     * because llama.cpp needs a real file path: content:// files from Google
     * Drive etc. cannot be opened by path. It can also be filled with `adb push`.
     */
    val appModelDir: File = app.getExternalFilesDir(null) ?: app.filesDir

    init {
        // Earlier builds stored picker URIs; they are no longer used.
        app.getSharedPreferences("models", 0).edit().clear().apply()
        detectModels()
    }

    /** Finds .gguf files in the app folder, sorted by their header, not their name. */
    fun detectModels() {
        viewModelScope.launch {
            val found = withContext(Dispatchers.IO) {
                appModelDir.listFiles { f -> f.isFile && f.name.endsWith(".gguf", true) }.orEmpty()
                    .sortedByDescending { it.lastModified() }
                    .map { it to it.inputStream().use(GgufInspector::inspect) }
            }
            found.firstOrNull { it.second.kind == GgufKind.TextModel }?.let { (f, _) ->
                modelFile = ModelFile(f.name, f.absolutePath)
            }
            found.firstOrNull { it.second.kind == GgufKind.VisionProjector }?.let { (f, _) ->
                mmprojFile = ModelFile(f.name, f.absolutePath)
            }
            fileMessage = if (found.isEmpty()) "No .gguf files in the app folder yet" else null
        }
    }

    /** Copies the picked files into the app folder, one after another. */
    fun onGgufPicked(uris: List<Uri>) {
        if (uris.isEmpty() || importJob?.isActive == true) return
        importJob = viewModelScope.launch {
            for (uri in uris) importOne(uri)
        }
    }

    fun cancelImport() {
        importJob?.cancel()
    }

    private suspend fun importOne(uri: Uri) {
        val resolver = getApplication<Application>().contentResolver
        val (name, size) = withContext(Dispatchers.IO) { queryNameAndSize(uri) }
        fileMessage = "Checking $name..."
        val info = withContext(Dispatchers.IO) {
            runCatching { resolver.openInputStream(uri)?.use(GgufInspector::inspect) }.getOrNull()
        }
        if (info == null || info.kind == GgufKind.NotGguf) {
            fileMessage = "$name is not a GGUF file"
            return
        }
        val isMmproj = info.kind == GgufKind.VisionProjector
        val target = File(appModelDir, name)

        // Same name and size already in the folder: reuse it.
        val alreadyThere = target.exists() && size > 0 && target.length() == size
        if (!alreadyThere) {
            if (size > 0 && appModelDir.usableSpace < size + 200L * 1024 * 1024) {
                fileMessage = "Not enough free storage to copy $name (${size / 1_000_000} MB needed)"
                return
            }
            val tmp = File(appModelDir, "$name.part")
            try {
                importProgress = ImportProgress(name, 0, size)
                withContext(Dispatchers.IO) {
                    val input = resolver.openInputStream(uri) ?: error("cannot open file")
                    input.use {
                        tmp.outputStream().use { output ->
                            val buf = ByteArray(4 * 1024 * 1024)
                            var copied = 0L
                            var lastReport = 0L
                            while (true) {
                                ensureActive()
                                val n = input.read(buf)
                                if (n < 0) break
                                output.write(buf, 0, n)
                                copied += n
                                if (copied - lastReport >= 16L * 1024 * 1024) {
                                    lastReport = copied
                                    val done = copied
                                    withContext(Dispatchers.Main) { importProgress = ImportProgress(name, done, size) }
                                }
                            }
                        }
                    }
                    if (target.exists()) target.delete()
                    check(tmp.renameTo(target)) { "could not save file" }
                }
            } catch (t: Throwable) {
                tmp.delete()
                importProgress = null
                if (t is CancellationException) {
                    fileMessage = "Copy of $name cancelled"
                    throw t
                }
                fileMessage = "Copy of $name failed: ${t.message}"
                return
            }
            importProgress = null
        }

        val file = ModelFile(name, target.absolutePath)
        if (isMmproj) mmprojFile = file else modelFile = file
        fileMessage = if (isMmproj) "Vision projector ready: $name"
        else "Text model ready: $name (${info.architecture ?: "unknown arch"})"
    }

    private fun queryNameAndSize(uri: Uri): Pair<String, Long> {
        val resolver = getApplication<Application>().contentResolver
        var name: String? = null
        var size = -1L
        runCatching {
            resolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME, OpenableColumns.SIZE), null, null, null)?.use {
                if (it.moveToFirst()) {
                    name = it.getString(0)
                    if (!it.isNull(1)) size = it.getLong(1)
                }
            }
        }
        val badChars = setOf('/', '\\', ':', '*', '?', '"', '<', '>', '|')
        val safe = (name ?: "model.gguf").map { if (it in badChars) '_' else it }.joinToString("")
        return (if (safe.endsWith(".gguf", true)) safe else "$safe.gguf") to size
    }

    fun clearMmproj() {
        mmprojFile = null
    }

    fun loadModel(nCtx: Int = 4096) {
        val model = modelFile ?: return
        if (loadState == LoadState.Loading) return
        stopGeneration()
        loadState = LoadState.Loading
        viewModelScope.launch {
            try {
                val cores = Runtime.getRuntime().availableProcessors()
                val threads = if (cores >= 8) 4 else max(1, cores - 2)
                val t0 = System.currentTimeMillis()
                engine.load(model.path, mmprojFile?.path, nCtx, threads)
                messages.clear()
                loadState = LoadState.Ready(System.currentTimeMillis() - t0, engine.hasVision)
            } catch (t: Throwable) {
                loadState = LoadState.Failed(t.message ?: t.toString())
            }
        }
    }

    fun attachImage(uri: Uri) {
        viewModelScope.launch {
            pendingImage = withContext(Dispatchers.IO) { decodeImage(uri) }
        }
    }

    fun removeImage() {
        pendingImage = null
    }

    /**
     * Text (typed or spoken) goes to the Pi's small model. If it answers
     * "reroute", the Pi's camera image is fetched and the local VLM answers.
     * A manually attached image skips the Pi and goes straight to the local VLM.
     */
    fun send(text: String) {
        val prompt = text.trim()
        val image = pendingImage
        if (prompt.isEmpty() && image == null) return

        messages += ChatMessage(nextId++, Role.User, prompt, image)
        val reply = ChatMessage(nextId++, Role.Model).apply { streaming = true }
        messages += reply
        pendingImage = null
        isGenerating = true
        speech.stop()

        // A new question (e.g. spoken while the VLM is still answering) replaces the old one.
        val previous = generationJob
        previous?.cancel()
        var job: Job? = null
        job = viewModelScope.launch(start = CoroutineStart.LAZY) {
            try {
                previous?.join()
                if (image != null) {
                    runLocalVlm(prompt.ifEmpty { "Describe this image." }, image, reply)
                } else {
                    askPi(prompt, reply)
                }
            } catch (t: Throwable) {
                if (t !is CancellationException) {
                    val msg = t.message ?: t.toString()
                    reply.error = msg
                    if (speakReplies) speech.say("Sorry, something went wrong.")
                }
            } finally {
                reply.status = null
                reply.streaming = false
                if (generationJob === job) isGenerating = false
            }
        }
        generationJob = job
        job.start()
    }

    private suspend fun askPi(prompt: String, reply: ChatMessage) {
        val pi = PiClient(piBaseUrl, piImagePath)
        reply.status = "Asking small model on Pi..."
        val result = try {
            pi.querySmallModel(prompt)
        } catch (t: Throwable) {
            if (t is CancellationException) throw t
            throw IllegalStateException("Could not reach Pi at $piBaseUrl: ${t.message ?: t}", t)
        }
        when (result) {
            is SmallModelResult.Answer -> {
                reply.source = "Pi small model"
                reply.text = result.text
                if (speakReplies) speech.say(result.text)
            }
            is SmallModelResult.Reroute -> {
                // The reroute reply already carries the frame; /frame.jpg serves the same bytes.
                val embedded = withContext(Dispatchers.Default) { pi.decodeEmbedded(result.imageB64) }
                val image = embedded ?: try {
                    reply.status = "Small model rerouted - fetching image from Pi..."
                    pi.fetchImage()
                } catch (t: Throwable) {
                    if (t is CancellationException) throw t
                    throw IllegalStateException("Could not get image from Pi: ${t.message ?: t}", t)
                }
                Log.d("ChatViewModel", "reroute (${result.reason}): image ${image.width}x${image.height} " +
                    if (embedded != null) "from reply" else "from ${piImagePath}")
                val ready = loadState as? LoadState.Ready
                check(ready != null && ready.vision) {
                    "Small model rerouted to the VLM, but no vision model is loaded. Load a model with its mmproj file."
                }
                // Show the image the VLM is looking at, above its answer.
                reply.image = image
                runLocalVlm(prompt, image, reply)
            }
        }
    }

    private suspend fun runLocalVlm(prompt: String, image: Bitmap?, reply: ChatMessage) {
        check(loadState is LoadState.Ready) { "Load a model first" }
        reply.source = "Local VLM"
        reply.status = "Running vision model..."
        val chunker = SentenceChunker()
        try {
            engine.generate(prompt, image).collect { ev ->
                when (ev) {
                    is GenerationEvent.Token -> {
                        reply.status = null
                        reply.text += ev.text
                        if (speakReplies) chunker.add(ev.text).forEach(speech::enqueue)
                    }
                    is GenerationEvent.Done -> reply.metrics = ev.metrics
                }
            }
        } finally {
            reply.streaming = false
        }
        if (speakReplies) speech.enqueue(chunker.flush())
    }

    fun stopGeneration() {
        generationJob?.cancel()
        speech.stop()
    }

    fun newChat() {
        stopGeneration()
        viewModelScope.launch {
            generationJob?.join()
            engine.reset()
            messages.clear()
        }
    }

    /** Decodes and downsizes to at most 1024 px on the long side (Gemma 3 uses 896x896). */
    private fun decodeImage(uri: Uri): Bitmap {
        val resolver = getApplication<Application>().contentResolver
        val maxSide = 1024
        return if (Build.VERSION.SDK_INT >= 28) {
            ImageDecoder.decodeBitmap(ImageDecoder.createSource(resolver, uri)) { decoder, info, _ ->
                decoder.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
                val (w, h) = info.size.width to info.size.height
                val scale = maxSide.toFloat() / max(w, h)
                if (scale < 1f) decoder.setTargetSize((w * scale).toInt(), (h * scale).toInt())
            }
        } else {
            val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
            resolver.openInputStream(uri).use { BitmapFactory.decodeStream(it, null, bounds) }
            var sample = 1
            while (max(bounds.outWidth, bounds.outHeight) / (sample * 2) >= maxSide) sample *= 2
            val opts = BitmapFactory.Options().apply { inSampleSize = sample }
            resolver.openInputStream(uri).use { BitmapFactory.decodeStream(it, null, opts) }
                ?: error("Could not decode image")
        }
    }

    override fun onCleared() {
        importJob?.cancel()
        generationJob?.cancel()
        speechInput.destroy()
        speech.shutdown()
        // Runs after cancellation on the engine's single thread.
        runBlocking { engine.unload() }
    }

    companion object {
        const val DEFAULT_PI_URL = "http://10.0.0.95:8000"
        /** The Pi serves the camera frame it captured for the previous /small_model question here. */
        const val DEFAULT_IMAGE_PATH = "/frame.jpg"
    }
}
