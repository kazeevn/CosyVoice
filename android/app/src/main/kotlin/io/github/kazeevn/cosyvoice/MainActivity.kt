package io.github.kazeevn.cosyvoice

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.activity.viewModels
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.AssistChip
import androidx.compose.material3.Button
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.FilterChip
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Scaffold
import androidx.compose.material3.SegmentedButton
import androidx.compose.material3.SegmentedButtonDefaults
import androidx.compose.material3.SingleChoiceSegmentedButtonRow
import androidx.compose.material3.Slider
import androidx.compose.material3.SnackbarHost
import androidx.compose.material3.SnackbarHostState
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TopAppBar
import androidx.compose.material3.dynamicDarkColorScheme
import androidx.compose.material3.dynamicLightColorScheme
import androidx.compose.material3.rememberModalBottomSheetState
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalConfiguration
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.unit.dp
import androidx.core.content.FileProvider
import java.util.Locale
import kotlin.math.roundToInt
import kotlinx.coroutines.launch

class MainActivity : ComponentActivity() {
    private val model: MainViewModel by viewModels()

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        if (savedInstanceState == null) receive(intent)
        setContent {
            MaterialTheme(if (isSystemInDarkTheme()) dynamicDarkColorScheme(this) else dynamicLightColorScheme(this)) { Main(model) }
        }
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        receive(intent)
    }

    /** Text shared from another app. */
    private fun receive(i: Intent) {
        if (i.action == Intent.ACTION_SEND) i.getStringExtra(Intent.EXTRA_TEXT)?.let(model::edit)
    }
}

/** The model was trained with these very words (instruct_list in cosyvoice/utils/common.py); they work in all languages. */
private val STYLES = listOf(
    R.string.style_neutral to "",
    R.string.style_loud to "Please say a sentence as loudly as possible.",
    R.string.style_soft to "Please say a sentence in a very soft voice.",
    R.string.style_slow to "请用尽可能慢地语速说一句话。",
    R.string.style_fast to "请用尽可能快地语速说一句话。",
    R.string.style_happy to "请非常开心地说一句话。",
    R.string.style_sad to "请非常伤心地说一句话。",
    R.string.style_angry to "请非常生气地说一句话。",
)

@Composable
private fun locale(): Locale = LocalConfiguration.current.locales[0]

@Composable
private fun one(x: Double) = String.format(locale(), "%.1f", x)

@OptIn(ExperimentalMaterial3Api::class)
@Composable
private fun Main(m: MainViewModel) {
    val context = LocalContext.current
    val engine by m.engine.collectAsState()
    val snackbar = remember { SnackbarHostState() }
    val scope = rememberCoroutineScope()
    var adding by rememberSaveable { mutableStateOf(false) }
    val saved = stringResource(R.string.saved)
    val save = rememberLauncherForActivityResult(ActivityResultContracts.CreateDocument("audio/wav")) { uri ->
        if (uri != null) m.save(uri) { scope.launch { snackbar.showSnackbar(saved) } }
    }
    Scaffold(
        topBar = {
            TopAppBar(title = { Text(stringResource(R.string.app_name)) }, actions = {
                TextButton({ context.startActivity(Intent("com.android.settings.TTS_SETTINGS")) }) { Text(stringResource(R.string.tts_settings)) }
            })
        },
        bottomBar = { Controls(m, engine, { save.launch("speech.wav") }) },
        snackbarHost = { SnackbarHost(snackbar) },
    ) { padding ->
        Column(
            Modifier.fillMaxSize().padding(padding).verticalScroll(rememberScrollState()).padding(horizontal = 16.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            OutlinedTextField(m.text, m::edit, Modifier.fillMaxWidth(), label = { Text(stringResource(R.string.text)) }, minLines = 5, maxLines = 12)
            VoicePicker(m) { adding = true }
            Column {
                Text(stringResource(R.string.quality), style = MaterialTheme.typography.titleSmall)
                SingleChoiceSegmentedButtonRow(Modifier.fillMaxWidth().padding(top = 4.dp)) {
                    val names = listOf(R.string.q_fast, R.string.q_balanced, R.string.q_best)
                    Settings.STEPS.forEachIndexed { i, n ->
                        SegmentedButton(m.steps == n, { m.quality(n) }, SegmentedButtonDefaults.itemShape(i, names.size)) { Text(stringResource(names[i])) }
                    }
                }
            }
            Column {
                Text(stringResource(R.string.speed, String.format(locale(), "%.2f", m.speed)), style = MaterialTheme.typography.titleSmall)
                Slider(m.speed, { m.rate((it * 20).roundToInt() / 20f) }, valueRange = 0.5f..2f)
            }
            Column {
                Text(stringResource(R.string.style), style = MaterialTheme.typography.titleSmall)
                FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    for ((name, instruction) in STYLES) FilterChip(m.style == instruction, { m.instruct(instruction) }, { Text(stringResource(name)) })
                }
                OutlinedTextField(
                    m.style, m::instruct, Modifier.fillMaxWidth(), singleLine = true, label = { Text(stringResource(R.string.instruction)) },
                )
            }
        }
    }
    if (adding) NewVoice(m) {
        adding = false
        m.discardClip()
    }
}

@Composable
private fun Controls(m: MainViewModel, engine: Speech.State, save: () -> Unit) {
    val context = LocalContext.current
    Column(Modifier.fillMaxWidth().imePadding().navigationBarsPadding().padding(16.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
        val s = m.stats
        val e = m.error
        val busy = m.phase != MainViewModel.Phase.IDLE
        val status = when {
            e != null -> stringResource(R.string.failed, e)
            engine == Speech.State.LOADING -> stringResource(R.string.loading)
            m.phase == MainViewModel.Phase.THINKING -> stringResource(R.string.thinking)
            s != null -> stringResource(R.string.stats, one(s.audioMs / 1e3), one(s.totalMs / 1e3), one(s.firstAudioMs / 1e3))
            busy -> stringResource(R.string.speaking)
            else -> ""
        }
        if (engine == Speech.State.LOADING || m.phase == MainViewModel.Phase.THINKING) LinearProgressIndicator(Modifier.fillMaxWidth())
        if (status.isNotEmpty()) Text(status, style = MaterialTheme.typography.bodySmall, color = if (e != null) MaterialTheme.colorScheme.error else MaterialTheme.colorScheme.onSurfaceVariant)
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalAlignment = Alignment.CenterVertically) {
            if (busy) FilledTonalButton(m::stop, Modifier.weight(1f)) { Text(stringResource(R.string.stop)) }
            else Button(m::speak, Modifier.weight(1f), enabled = m.text.isNotBlank()) { Text(stringResource(R.string.speak)) }
            OutlinedButton(save, enabled = m.audio != null) { Text(stringResource(R.string.save)) }
            OutlinedButton({
                m.sharedFile { f ->
                    val uri = FileProvider.getUriForFile(context, "${context.packageName}.files", f)
                    val i = Intent(Intent.ACTION_SEND).setType("audio/wav").putExtra(Intent.EXTRA_STREAM, uri).addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
                    context.startActivity(Intent.createChooser(i, null))
                }
            }, enabled = m.audio != null) { Text(stringResource(R.string.share)) }
        }
    }
}

@Composable
private fun VoicePicker(m: MainViewModel, add: () -> Unit) {
    var deleting by remember { mutableStateOf<VoiceInfo?>(null) }
    Column {
        Text(stringResource(R.string.voice), style = MaterialTheme.typography.titleSmall)
        FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            for (v in m.voices) FilterChip(
                m.voice.id == v.id, { m.choose(v) }, { Text(v.name) },
                trailingIcon = if (v.builtIn || m.voice.id != v.id) null else ({ TextButton({ deleting = v }) { Text(stringResource(R.string.delete)) } }),
            )
            AssistChip(add, { Text("+ " + stringResource(R.string.new_voice)) })
        }
    }
    deleting?.let { v ->
        AlertDialog(
            { deleting = null },
            { TextButton({ m.delete(v); deleting = null }) { Text(stringResource(R.string.delete)) } },
            dismissButton = { TextButton({ deleting = null }) { Text(stringResource(R.string.cancel)) } },
            text = { Text(stringResource(R.string.delete_voice, v.name)) },
        )
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
private fun NewVoice(m: MainViewModel, close: () -> Unit) {
    val context = LocalContext.current
    val needMic = stringResource(R.string.need_mic)
    val permission = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { if (it) m.startRecording() else m.error = needMic }
    val pick = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { if (it != null) m.pick(it) }
    var name by rememberSaveable { mutableStateOf("") }
    var transcript by rememberSaveable { mutableStateOf("") }
    var language by rememberSaveable { mutableStateOf("ru") }
    ModalBottomSheet(close, sheetState = rememberModalBottomSheetState(skipPartiallyExpanded = true)) {
        Column(
            Modifier.fillMaxWidth().verticalScroll(rememberScrollState()).imePadding().padding(start = 16.dp, end = 16.dp, bottom = 24.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            Text(stringResource(R.string.new_voice), style = MaterialTheme.typography.titleLarge)
            Text(stringResource(R.string.clone_info), style = MaterialTheme.typography.bodyMedium)
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                if (m.recording) Button(m::stopRecording) { Text(stringResource(R.string.finish)) }
                else Button({
                    if (context.checkSelfPermission(Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED) m.startRecording()
                    else permission.launch(Manifest.permission.RECORD_AUDIO)
                }, enabled = !m.cloning) { Text(stringResource(R.string.record)) }
                OutlinedButton({ pick.launch(arrayOf("audio/*")) }, enabled = !m.recording && !m.cloning) { Text(stringResource(R.string.pick)) }
            }
            if (m.recording) LinearProgressIndicator({ m.level.coerceIn(0f, 1f) }, Modifier.fillMaxWidth())
            m.clip?.let { c ->
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Text(stringResource(R.string.clip, one(c.seconds.toDouble())), Modifier.weight(1f))
                    TextButton(m::listen) { Text(stringResource(R.string.listen)) }
                }
            }
            OutlinedTextField(name, { name = it }, Modifier.fillMaxWidth(), singleLine = true, label = { Text(stringResource(R.string.name)) })
            OutlinedTextField(
                transcript, { transcript = it }, Modifier.fillMaxWidth(), minLines = 2,
                label = { Text(stringResource(R.string.transcript)) }, supportingText = { Text(stringResource(R.string.transcript_hint)) },
            )
            Text(stringResource(R.string.language), style = MaterialTheme.typography.titleSmall)
            FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                for (l in Languages.LOCALES) FilterChip(language == l.language, { language = l.language }, { Text(l.getDisplayLanguage(locale())) })
            }
            m.error?.let { Text(stringResource(R.string.failed, it), color = MaterialTheme.colorScheme.error) }
            if (m.cloning) {
                Text(stringResource(R.string.creating))
                LinearProgressIndicator(Modifier.fillMaxWidth())
            }
            Button(
                { m.create(name.trim(), language, transcript, close) }, Modifier.fillMaxWidth(),
                enabled = !m.cloning && !m.recording && name.isNotBlank() && (m.clip?.seconds ?: 0f) >= Cloner.MIN_SECONDS,
            ) { Text(stringResource(R.string.create)) }
        }
    }
}
