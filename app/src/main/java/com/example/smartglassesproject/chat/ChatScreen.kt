package com.example.smartglassesproject.chat

import android.Manifest
import android.content.pm.PackageManager
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TopAppBar
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.platform.LocalContext
import androidx.core.content.ContextCompat
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.lifecycle.viewmodel.compose.viewModel
import com.example.smartglassesproject.llm.GenerationMetrics
import java.util.Locale

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun ChatScreen(vm: ChatViewModel = viewModel()) {
    var showSetup by rememberSaveable { mutableStateOf(true) }
    var showPi by rememberSaveable { mutableStateOf(false) }
    val state = vm.loadState
    LaunchedEffect(state) { if (state is LoadState.Ready) showSetup = false }

    Scaffold(
        topBar = {
            TopAppBar(
                title = {
                    Column {
                        Text("Smart Glasses")
                        Text(
                            when (state) {
                                LoadState.NotLoaded -> "Pi: ${vm.piBaseUrl} - no local VLM loaded"
                                LoadState.Loading -> "Loading model..."
                                is LoadState.Ready -> "Ready - ${if (state.vision) "text + vision" else "text only"} - loaded in ${fmtMs(state.loadMs.toDouble())}"
                                is LoadState.Failed -> "Load failed"
                            },
                            style = MaterialTheme.typography.labelSmall,
                        )
                    }
                },
                actions = {
                    TextButton(onClick = vm::newChat) { Text("New") }
                    TextButton(onClick = { showPi = !showPi }) { Text("Pi") }
                    TextButton(onClick = { showSetup = !showSetup }) { Text("Model") }
                },
            )
        },
    ) { padding ->
        Column(
            Modifier
                .fillMaxSize()
                .padding(padding)
                .imePadding()
        ) {
            if (showPi) {
                PiSettings(vm, onDone = { showPi = false })
            }
            if (showSetup) {
                ModelSetup(vm)
            }
            MessageList(vm, Modifier.weight(1f))
            InputBar(vm)
        }
    }
}

@Composable
private fun ModelSetup(vm: ChatViewModel) {
    // Select one or both .gguf files anywhere on the phone (Downloads, SD card, Drive...).
    // Each file's header decides whether it is the text model or the vision mmproj.
    val pickGguf = rememberLauncherForActivityResult(ActivityResultContracts.OpenMultipleDocuments()) { uris ->
        vm.onGgufPicked(uris)
    }
    val state = vm.loadState
    val importing = vm.importProgress

    Card(Modifier.fillMaxWidth().padding(12.dp)) {
        Column(Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Text("Model files", style = MaterialTheme.typography.titleSmall)
            FileRow("Text model", vm.modelFile?.displayName ?: "not selected")
            FileRow("Vision (mmproj)", vm.mmprojFile?.displayName ?: "not selected - text only")
            FilledTonalButton(
                onClick = { pickGguf.launch(arrayOf("*/*")) },
                enabled = importing == null,
                modifier = Modifier.fillMaxWidth(),
            ) { Text("Choose .gguf files from phone") }
            if (importing != null) {
                Text(
                    "Copying ${importing.name} into the app: ${importing.copiedBytes / 1_000_000} / " +
                        "${importing.totalBytes / 1_000_000} MB",
                    style = MaterialTheme.typography.bodySmall,
                )
                Row(verticalAlignment = Alignment.CenterVertically) {
                    LinearProgressIndicator(progress = { importing.fraction }, modifier = Modifier.weight(1f))
                    TextButton(onClick = vm::cancelImport) { Text("Cancel") }
                }
            } else {
                vm.fileMessage?.let { Text(it, style = MaterialTheme.typography.bodySmall) }
            }
            Text(
                "Tip: or copy the .gguf files to\n${vm.appModelDir.absolutePath}\nand tap Rescan.",
                style = MaterialTheme.typography.bodySmall,
            )
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalAlignment = Alignment.CenterVertically) {
                Button(
                    onClick = { vm.loadModel() },
                    enabled = vm.modelFile != null && state != LoadState.Loading && importing == null,
                ) { Text(if (state is LoadState.Ready) "Reload" else "Load") }
                OutlinedButton(onClick = vm::detectModels) { Text("Rescan") }
                if (vm.mmprojFile != null) TextButton(onClick = vm::clearMmproj) { Text("No vision") }
                if (state == LoadState.Loading) CircularProgressIndicator(Modifier.size(24.dp))
            }
            if (state is LoadState.Failed) {
                Text(state.message, color = MaterialTheme.colorScheme.error)
            }
        }
    }
}

@Composable
private fun PiSettings(vm: ChatViewModel, onDone: () -> Unit) {
    var url by rememberSaveable { mutableStateOf(vm.piBaseUrl) }
    var imagePath by rememberSaveable { mutableStateOf(vm.piImagePath) }
    var speak by rememberSaveable { mutableStateOf(vm.speakReplies) }
    Card(Modifier.fillMaxWidth().padding(12.dp)) {
        Column(Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Text("Raspberry Pi server", style = MaterialTheme.typography.titleSmall)
            OutlinedTextField(
                value = url, onValueChange = { url = it }, singleLine = true,
                label = { Text("Address (use the IP, not .local)") },
                modifier = Modifier.fillMaxWidth(),
            )
            OutlinedTextField(
                value = imagePath, onValueChange = { imagePath = it }, singleLine = true,
                label = { Text("Image endpoint path (used on reroute)") },
                modifier = Modifier.fillMaxWidth(),
            )
            Row(verticalAlignment = Alignment.CenterVertically) {
                Text("Speak replies aloud", Modifier.weight(1f))
                Switch(checked = speak, onCheckedChange = { speak = it })
            }
            Text(
                "Queries go to POST ${url.trimEnd('/')}/small_model. If it answers \"reroute\", the image is " +
                    "fetched from ${url.trimEnd('/')}${imagePath} and the local vision model answers.",
                style = MaterialTheme.typography.bodySmall,
            )
            Button(onClick = { vm.updatePiSettings(url, imagePath, speak); onDone() }) { Text("Save") }
        }
    }
}

@Composable
private fun FileRow(label: String, value: String) {
    Column(Modifier.fillMaxWidth()) {
        Text(label, style = MaterialTheme.typography.labelMedium)
        Text(value, style = MaterialTheme.typography.bodySmall, maxLines = 2)
    }
}

@Composable
private fun MessageList(vm: ChatViewModel, modifier: Modifier) {
    val listState = rememberLazyListState()
    val last = vm.messages.lastOrNull()
    // Keep the newest text in view while it streams.
    LaunchedEffect(vm.messages.size, last?.text?.length) {
        if (vm.messages.isNotEmpty()) listState.scrollToItem(vm.messages.lastIndex, Int.MAX_VALUE)
    }
    LazyColumn(
        modifier.fillMaxWidth(),
        state = listState,
        verticalArrangement = Arrangement.spacedBy(8.dp),
        contentPadding = androidx.compose.foundation.layout.PaddingValues(12.dp),
    ) {
        items(vm.messages, key = { it.id }) { MessageBubble(it) }
    }
}

@Composable
private fun MessageBubble(msg: ChatMessage) {
    val isUser = msg.role == Role.User
    Box(Modifier.fillMaxWidth(), contentAlignment = if (isUser) Alignment.CenterEnd else Alignment.CenterStart) {
        Column(
            Modifier
                .widthIn(max = 320.dp)
                .clip(RoundedCornerShape(14.dp))
                .background(
                    if (isUser) MaterialTheme.colorScheme.primaryContainer
                    else MaterialTheme.colorScheme.surfaceVariant
                )
                .padding(10.dp)
        ) {
            msg.source?.let {
                Text(it, style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
                Spacer(Modifier.height(4.dp))
            }
            msg.image?.let {
                Image(
                    it.asImageBitmap(), contentDescription = "attached image",
                    modifier = Modifier.size(180.dp).clip(RoundedCornerShape(8.dp)),
                    contentScale = ContentScale.Crop,
                )
                if (msg.text.isNotEmpty()) Spacer(Modifier.height(6.dp))
            }
            when {
                msg.text.isNotEmpty() -> SelectionContainer { Text(msg.text + if (msg.streaming) " ▍" else "") }
                msg.streaming -> Text(msg.status ?: "Thinking...", style = MaterialTheme.typography.bodySmall)
            }
            if (msg.text.isNotEmpty() && msg.streaming) msg.status?.let { Text(it, style = MaterialTheme.typography.bodySmall) }
            msg.error?.let { Text(it, color = MaterialTheme.colorScheme.error) }
            msg.metrics?.let { MetricsView(it) }
        }
    }
}

@Composable
private fun MetricsView(m: GenerationMetrics) {
    val lines = buildList {
        add("TTFT ${fmtMs(m.timeToFirstTokenMs)}  |  total ${fmtMs(m.totalMs)}")
        if (m.imageEncodeMs > 0) add("image encode ${fmtMs(m.imageEncodeMs)}")
        add("prefill ${m.promptTokens} tok in ${fmtMs(m.prefillMs)} (${fmt1(m.prefillTokensPerSec)} tok/s)")
        add("decode ${m.generatedTokens} tok in ${fmtMs(m.decodeMs)} (${fmt1(m.decodeTokensPerSec)} tok/s)")
        add("context ${m.contextUsed}/${m.contextSize}")
    }
    Spacer(Modifier.height(6.dp))
    Text(
        lines.joinToString("\n"),
        fontFamily = FontFamily.Monospace,
        fontSize = 11.sp,
        lineHeight = 14.sp,
        color = MaterialTheme.colorScheme.onSurfaceVariant,
    )
}

@Composable
private fun InputBar(vm: ChatViewModel) {
    var text by rememberSaveable { mutableStateOf("") }
    val context = LocalContext.current
    val pickImage = rememberLauncherForActivityResult(ActivityResultContracts.PickVisualMedia()) { uri ->
        uri?.let(vm::attachImage)
    }
    val askMic = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
        if (granted) vm.startListening() else vm.onMicPermissionDenied()
    }
    val ready = vm.loadState is LoadState.Ready
    val vision = (vm.loadState as? LoadState.Ready)?.vision == true

    Column(Modifier.fillMaxWidth().navigationBarsPadding().padding(8.dp)) {
        vm.pendingImage?.let { bmp ->
            Row(verticalAlignment = Alignment.CenterVertically) {
                Image(
                    bmp.asImageBitmap(), contentDescription = "image to send",
                    modifier = Modifier.size(64.dp).clip(RoundedCornerShape(8.dp)),
                    contentScale = ContentScale.Crop,
                )
                TextButton(onClick = vm::removeImage) { Text("Remove") }
            }
        }
        when {
            vm.isListening -> Text(
                vm.partialSpeech.ifEmpty { "Listening..." },
                style = MaterialTheme.typography.bodyMedium,
                modifier = Modifier.padding(4.dp),
            )
            vm.voiceMessage != null -> Text(
                vm.voiceMessage!!,
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.error,
                modifier = Modifier.padding(4.dp),
            )
        }
        Button(
            onClick = {
                when {
                    vm.isListening -> vm.stopListening()
                    ContextCompat.checkSelfPermission(context, Manifest.permission.RECORD_AUDIO) ==
                        PackageManager.PERMISSION_GRANTED -> vm.startListening()
                    else -> askMic.launch(Manifest.permission.RECORD_AUDIO)
                }
            },
            modifier = Modifier.fillMaxWidth().height(56.dp),
        ) { Text(if (vm.isListening) "Listening... tap to stop" else "Tap to speak") }
        Spacer(Modifier.height(6.dp))
        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(6.dp)) {
            OutlinedButton(
                onClick = { pickImage.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)) },
                enabled = ready && vision && !vm.isGenerating,
            ) { Text("Image") }
            OutlinedTextField(
                value = text,
                onValueChange = { text = it },
                modifier = Modifier.weight(1f),
                placeholder = { Text("Or type a question") },
                maxLines = 5,
            )
            if (vm.isGenerating) {
                Button(onClick = vm::stopGeneration) { Text("Stop") }
            } else {
                Button(
                    onClick = { vm.send(text); text = "" },
                    enabled = text.isNotBlank() || (vm.pendingImage != null && ready),
                ) { Text("Send") }
            }
        }
    }
}

private fun fmtMs(ms: Double) =
    if (ms >= 1000) String.format(Locale.US, "%.2f s", ms / 1000) else String.format(Locale.US, "%.0f ms", ms)

private fun fmt1(v: Double) = String.format(Locale.US, "%.1f", v)
