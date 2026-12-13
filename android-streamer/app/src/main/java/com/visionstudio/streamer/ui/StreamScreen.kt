package com.visionstudio.streamer.ui

import android.content.res.Configuration
import android.util.Size
import androidx.camera.core.CameraSelector
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.RowScope
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawing
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.windowInsetsPadding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.SegmentedButton
import androidx.compose.material3.SegmentedButtonDefaults
import androidx.compose.material3.SingleChoiceSegmentedButtonRow
import androidx.compose.material3.Slider
import androidx.compose.material3.SliderDefaults
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalClipboardManager
import androidx.compose.ui.platform.LocalConfiguration
import androidx.compose.ui.text.AnnotatedString
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.visionstudio.streamer.camera.CameraPreview
import com.visionstudio.streamer.stream.NetworkUtils
import com.visionstudio.streamer.stream.StreamEngine
import kotlinx.coroutines.delay
import kotlin.math.roundToInt

private data class CaptureOption(
    val label: String,
    val size: Size,
    val detail: String,
)

private val CaptureOptions = listOf(
    CaptureOption("480p", Size(640, 480), "640 × 480"),
    CaptureOption("720p", Size(1280, 720), "1280 × 720"),
    CaptureOption("1080p", Size(1920, 1080), "1920 × 1080"),
)

@Composable
fun StreamScreen(
    engine: StreamEngine,
    hasCameraPermission: Boolean,
    onRequestPermission: () -> Unit,
    onOpenViewer: (String) -> Unit,
) {
    var lensFacing by rememberSaveable {
        mutableIntStateOf(CameraSelector.LENS_FACING_BACK)
    }
    var resolutionIndex by rememberSaveable { mutableIntStateOf(1) }
    var targetFps by rememberSaveable { mutableIntStateOf(12) }
    var copiedUrl by remember { mutableStateOf<String?>(null) }

    val option = CaptureOptions[resolutionIndex]
    val configuration = LocalConfiguration.current
    val landscape = configuration.orientation == Configuration.ORIENTATION_LANDSCAPE
    val previewRatio = if (landscape) 4f / 3f else 3f / 4f

    LaunchedEffect(targetFps) { engine.targetFps = targetFps }
    LaunchedEffect(option) { engine.maxStreamWidth = option.size.width }
    LaunchedEffect(copiedUrl) {
        if (copiedUrl != null) {
            delay(1_600)
            copiedUrl = null
        }
    }

    val clipboard = LocalClipboardManager.current
    val address = remember(engine.isStreaming, engine.serverPort) { NetworkUtils.preferredAddress() }
    val host = address ?: "phone-ip"
    val port = engine.serverPort
    val streamUrl = "http://$host:$port/stream"
    val snapshotUrl = "http://$host:$port/snapshot.jpg"
    val viewerUrl = "http://$host:$port/"

    Column(
        modifier = Modifier
            .fillMaxSize()
            .background(StudioColors.Background)
            .windowInsetsPadding(WindowInsets.safeDrawing)
            .verticalScroll(rememberScrollState())
            .padding(horizontal = 18.dp, vertical = 16.dp),
        verticalArrangement = Arrangement.spacedBy(14.dp),
    ) {
        Header(
            streaming = engine.isStreaming,
            fps = engine.measuredFps,
            clients = engine.clientCount,
        )

        if (!hasCameraPermission) {
            StudioCard(title = "Camera access") {
                Text(
                    "Vision Streamer needs the camera to capture frames for the MJPEG stream.",
                    style = MaterialTheme.typography.bodyMedium,
                    color = StudioColors.Muted,
                )
                Spacer(Modifier.height(12.dp))
                Button(
                    onClick = onRequestPermission,
                    shape = RoundedCornerShape(10.dp),
                    colors = ButtonDefaults.buttonColors(
                        containerColor = StudioColors.Accent,
                        contentColor = Color(0xFF04141C),
                    ),
                ) {
                    Text("Grant camera access", fontWeight = FontWeight.SemiBold)
                }
            }
        }

        PreviewCard(
            engine = engine,
            lensFacing = lensFacing,
            option = option,
            aspectRatio = previewRatio,
            hasCameraPermission = hasCameraPermission,
        )

        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(10.dp),
        ) {
            Button(
                onClick = {
                    if (engine.isStreaming) {
                        engine.stop()
                    } else {
                        engine.start()
                    }
                },
                enabled = hasCameraPermission,
                modifier = Modifier
                    .weight(1f)
                    .height(52.dp),
                shape = RoundedCornerShape(12.dp),
                colors = ButtonDefaults.buttonColors(
                    containerColor = if (engine.isStreaming) StudioColors.Danger else StudioColors.Accent,
                    contentColor = if (engine.isStreaming) Color(0xFF1A0505) else Color(0xFF04141C),
                ),
            ) {
                Text(
                    if (engine.isStreaming) "Stop streaming" else "Start streaming",
                    style = MaterialTheme.typography.titleMedium,
                    fontWeight = FontWeight.SemiBold,
                )
            }
            OutlinedButton(
                onClick = {
                    lensFacing = if (lensFacing == CameraSelector.LENS_FACING_BACK) {
                        CameraSelector.LENS_FACING_FRONT
                    } else {
                        CameraSelector.LENS_FACING_BACK
                    }
                },
                modifier = Modifier.height(52.dp),
                shape = RoundedCornerShape(12.dp),
            ) {
                Text(
                    if (lensFacing == CameraSelector.LENS_FACING_BACK) "Front" else "Rear",
                    style = MaterialTheme.typography.titleMedium,
                )
            }
        }

        engine.error?.let { message ->
            Banner(text = message, color = StudioColors.Danger)
        }
        engine.cameraError?.let { message ->
            Banner(text = message, color = StudioColors.Warning)
        }

        StudioCard(title = "Capture quality") {
            SingleChoiceSegmentedButtonRow(modifier = Modifier.fillMaxWidth()) {
                CaptureOptions.forEachIndexed { index, candidate ->
                    SegmentedButton(
                        selected = index == resolutionIndex,
                        onClick = {
                            resolutionIndex = index
                            engine.maxStreamWidth = candidate.size.width
                        },
                        shape = SegmentedButtonDefaults.itemShape(index, CaptureOptions.size),
                        colors = SegmentedButtonDefaults.colors(
                            activeContainerColor = StudioColors.AccentSoft,
                            activeContentColor = StudioColors.Accent,
                            inactiveContainerColor = StudioColors.SurfaceHigh,
                            inactiveContentColor = StudioColors.Muted,
                            activeBorderColor = StudioColors.Accent,
                            inactiveBorderColor = StudioColors.Border,
                        ),
                    ) {
                        Text(candidate.label, style = MaterialTheme.typography.bodySmall)
                    }
                }
            }

            Spacer(Modifier.height(16.dp))

            Row(verticalAlignment = Alignment.CenterVertically) {
                Text(
                    "FRAME RATE",
                    style = MaterialTheme.typography.labelSmall,
                    color = StudioColors.Muted,
                )
                Spacer(Modifier.weight(1f))
                Text(
                    "$targetFps fps",
                    style = MaterialTheme.typography.bodyMedium,
                    color = StudioColors.Accent,
                    fontFamily = FontFamily.Monospace,
                )
            }
            Slider(
                value = targetFps.toFloat(),
                onValueChange = { targetFps = it.roundToInt().coerceIn(5, 30) },
                valueRange = 5f..30f,
                steps = 24,
                colors = SliderDefaults.colors(
                    thumbColor = StudioColors.Accent,
                    activeTrackColor = StudioColors.Accent,
                    inactiveTrackColor = StudioColors.Border,
                    activeTickColor = StudioColors.Background,
                    inactiveTickColor = StudioColors.Surface,
                ),
            )
            Text(
                "Higher frame rates look smoother but use more battery and Wi-Fi bandwidth.",
                style = MaterialTheme.typography.bodySmall,
                color = StudioColors.Muted,
            )

            Spacer(Modifier.height(12.dp))
            Text(
                "Requested ${option.detail}  ·  camera: ${engine.cameraSize.ifBlank { "binding…" }}" +
                    if (engine.streamSize != "—") "  ·  encoded ${engine.streamSize}" else "",
                style = MaterialTheme.typography.bodySmall,
                color = StudioColors.Muted,
            )
        }

        StudioCard(
            title = "Connect the studio",
            trailing = {
                Text(
                    if (engine.isStreaming) "LIVE" else "IDLE",
                    style = MaterialTheme.typography.labelSmall,
                    color = if (engine.isStreaming) StudioColors.Success else StudioColors.Muted,
                )
            },
        ) {
            Text(
                "In Vision Studio on Windows choose “Android IP camera (MJPEG)” and paste the stream URL. " +
                    "Both devices must be on the same Wi-Fi network.",
                style = MaterialTheme.typography.bodyMedium,
                color = StudioColors.Muted,
            )
            Spacer(Modifier.height(14.dp))

            UrlRow(
                label = "MJPEG stream",
                value = streamUrl,
                copied = copiedUrl == streamUrl,
                onCopy = {
                    clipboard.setText(AnnotatedString(streamUrl))
                    copiedUrl = streamUrl
                },
            )
            Spacer(Modifier.height(10.dp))
            UrlRow(
                label = "Snapshot",
                value = snapshotUrl,
                copied = copiedUrl == snapshotUrl,
                onCopy = {
                    clipboard.setText(AnnotatedString(snapshotUrl))
                    copiedUrl = snapshotUrl
                },
            )
            Spacer(Modifier.height(10.dp))

            Row(verticalAlignment = Alignment.CenterVertically) {
                Column(Modifier.weight(1f)) {
                    Text(
                        "WEB VIEWER",
                        style = MaterialTheme.typography.labelSmall,
                        color = StudioColors.Muted,
                    )
                    Text(
                        viewerUrl,
                        style = MaterialTheme.typography.bodyMedium,
                        fontFamily = FontFamily.Monospace,
                        color = StudioColors.Text,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                    )
                }
                TextButton(onClick = { onOpenViewer(viewerUrl) }) {
                    Text("Open", color = StudioColors.Accent)
                }
            }

            if (address == null) {
                Spacer(Modifier.height(8.dp))
                Text(
                    "No Wi-Fi address detected. Join a Wi-Fi network so the studio can reach this phone.",
                    style = MaterialTheme.typography.bodySmall,
                    color = StudioColors.Warning,
                )
            }

            Spacer(Modifier.height(14.dp))
            Text(
                "The stream stops automatically when the app goes to the background. " +
                    "Keep this screen open while streaming.",
                style = MaterialTheme.typography.bodySmall,
                color = StudioColors.Muted,
            )
        }

        Text(
            "Vision Studio · Android source for the labeling and narration pipeline",
            style = MaterialTheme.typography.bodySmall,
            color = StudioColors.Muted,
            textAlign = TextAlign.Center,
            modifier = Modifier
                .fillMaxWidth()
                .padding(top = 6.dp, bottom = 80.dp),
        )
    }
}

@Composable
private fun Header(streaming: Boolean, fps: Float, clients: Int) {
    Row(verticalAlignment = Alignment.CenterVertically) {
        Column(Modifier.weight(1f)) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Text(
                    "VISION STREAMER",
                    style = MaterialTheme.typography.labelSmall.copy(letterSpacing = 2.sp),
                    color = StudioColors.Text,
                )
                Spacer(Modifier.width(8.dp))
                Box(
                    Modifier
                        .size(7.dp)
                        .clip(CircleShape)
                        .background(StudioColors.Accent),
                )
            }
            Spacer(Modifier.height(2.dp))
            Text(
                "Phone camera → MJPEG → Windows studio",
                style = MaterialTheme.typography.bodySmall,
                color = StudioColors.Muted,
            )
        }
        StatusPill(streaming = streaming, fps = fps, clients = clients)
    }
}

@Composable
private fun StatusPill(streaming: Boolean, fps: Float, clients: Int) {
    val color = if (streaming) StudioColors.Success else StudioColors.Muted
    val shape = RoundedCornerShape(50)
    Row(
        modifier = Modifier
            .clip(shape)
            .background(if (streaming) StudioColors.Success.copy(alpha = 0.14f) else StudioColors.Surface)
            .border(1.dp, if (streaming) StudioColors.Success.copy(alpha = 0.45f) else StudioColors.Border, shape)
            .padding(horizontal = 11.dp, vertical = 6.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Box(
            Modifier
                .size(6.dp)
                .clip(CircleShape)
                .background(color),
        )
        Spacer(Modifier.width(7.dp))
        Text(
            if (streaming) {
                val rate = if (fps > 0f) " · ${fps.roundToInt()} fps" else ""
                "LIVE$rate · ${clients} client${if (clients == 1) "" else "s"}"
            } else {
                "IDLE"
            },
            style = MaterialTheme.typography.labelSmall,
            color = color,
        )
    }
}

@Composable
private fun PreviewCard(
    engine: StreamEngine,
    lensFacing: Int,
    option: CaptureOption,
    aspectRatio: Float,
    hasCameraPermission: Boolean,
) {
    val shape = RoundedCornerShape(18.dp)
    Box(
        modifier = Modifier
            .fillMaxWidth()
            .aspectRatio(aspectRatio)
            .clip(shape)
            .background(Color.Black)
            .border(1.dp, StudioColors.Border, shape),
    ) {
        if (hasCameraPermission) {
            CameraPreview(
                engine = engine,
                lensFacing = lensFacing,
                captureSize = option.size,
                modifier = Modifier.fillMaxSize(),
            )
        } else {
            Column(
                modifier = Modifier
                    .fillMaxSize()
                    .padding(24.dp),
                verticalArrangement = Arrangement.Center,
                horizontalAlignment = Alignment.CenterHorizontally,
            ) {
                Text(
                    "Camera preview",
                    style = MaterialTheme.typography.titleMedium,
                    color = StudioColors.Muted,
                )
                Spacer(Modifier.height(4.dp))
                Text(
                    "Grant camera access to see the live view.",
                    style = MaterialTheme.typography.bodySmall,
                    color = StudioColors.Muted,
                )
            }
        }

        Row(
            modifier = Modifier
                .align(Alignment.TopStart)
                .padding(12.dp),
            horizontalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            OverlayChip(
                text = if (engine.isStreaming) "● LIVE" else "○ IDLE",
                color = if (engine.isStreaming) StudioColors.Success else StudioColors.Muted,
            )
            if (engine.streamSize != "—") {
                OverlayChip(text = engine.streamSize, color = StudioColors.Text)
            }
        }

        Box(
            modifier = Modifier
                .align(Alignment.BottomCenter)
                .fillMaxWidth()
                .background(
                    Brush.verticalGradient(
                        listOf(Color.Transparent, Color.Black.copy(alpha = 0.62f)),
                    ),
                )
                .padding(horizontal = 14.dp, vertical = 10.dp),
        ) {
            Text(
                if (engine.isStreaming) {
                    "${engine.clientCount} client(s) · ${engine.frameCount} frames pushed"
                } else {
                    "Preview only · press Start streaming to serve frames"
                },
                style = MaterialTheme.typography.bodySmall,
                color = StudioColors.Text.copy(alpha = 0.85f),
            )
        }
    }
}

@Composable
private fun OverlayChip(text: String, color: Color) {
    val shape = RoundedCornerShape(50)
    Box(
        Modifier
            .clip(shape)
            .background(Color.Black.copy(alpha = 0.55f))
            .border(1.dp, StudioColors.Border, shape)
            .padding(horizontal = 10.dp, vertical = 4.dp),
    ) {
        Text(text, style = MaterialTheme.typography.labelSmall, color = color)
    }
}

@Composable
private fun UrlRow(
    label: String,
    value: String,
    copied: Boolean,
    onCopy: () -> Unit,
) {
    Row(verticalAlignment = Alignment.CenterVertically) {
        Column(Modifier.weight(1f)) {
            Text(label.uppercase(), style = MaterialTheme.typography.labelSmall, color = StudioColors.Muted)
            Text(
                value,
                style = MaterialTheme.typography.bodyMedium,
                fontFamily = FontFamily.Monospace,
                color = StudioColors.Text,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis,
            )
        }
        TextButton(onClick = onCopy) {
            Text(
                if (copied) "Copied" else "Copy",
                color = if (copied) StudioColors.Success else StudioColors.Accent,
            )
        }
    }
}

@Composable
private fun Banner(text: String, color: Color) {
    val shape = RoundedCornerShape(12.dp)
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .clip(shape)
            .background(color.copy(alpha = 0.12f))
            .border(1.dp, color.copy(alpha = 0.4f), shape)
            .padding(horizontal = 14.dp, vertical = 10.dp),
    ) {
        Text(text, style = MaterialTheme.typography.bodySmall, color = color)
    }
}

@Composable
fun StudioCard(
    title: String,
    trailing: @Composable RowScope.() -> Unit = {},
    content: @Composable ColumnScope.() -> Unit,
) {
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(16.dp))
            .background(StudioColors.Surface)
            .border(1.dp, StudioColors.Border, RoundedCornerShape(16.dp))
            .padding(18.dp),
    ) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Text(
                title.uppercase(),
                style = MaterialTheme.typography.labelSmall.copy(letterSpacing = 1.6.sp),
                color = StudioColors.Muted,
            )
            Spacer(Modifier.weight(1f))
            trailing()
        }
        Spacer(Modifier.height(14.dp))
        content()
    }
}
