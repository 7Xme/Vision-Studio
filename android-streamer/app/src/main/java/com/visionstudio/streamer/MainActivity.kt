package com.visionstudio.streamer

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.net.Uri
import android.os.Bundle
import android.view.WindowManager
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.core.content.ContextCompat
import com.visionstudio.streamer.stream.StreamEngine
import com.visionstudio.streamer.ui.StreamScreen
import com.visionstudio.streamer.ui.VisionTheme

class MainActivity : ComponentActivity() {

    private var engine: StreamEngine? = null

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)

        val streamEngine = StreamEngine(applicationContext)
        engine = streamEngine

        setContent {
            var hasCamera by remember { mutableStateOf(hasCameraPermission()) }

            val permissionLauncher = rememberLauncherForActivityResult(
                ActivityResultContracts.RequestPermission(),
            ) { granted ->
                hasCamera = granted
                if (!granted) {
                    streamEngine.cameraError =
                        "Camera permission was denied. Grant it in Settings → Apps → Vision Streamer."
                }
            }

            LaunchedEffect(Unit) {
                if (!hasCamera) {
                    permissionLauncher.launch(Manifest.permission.CAMERA)
                }
            }

            VisionTheme {
                StreamScreen(
                    engine = streamEngine,
                    hasCameraPermission = hasCamera,
                    onRequestPermission = { permissionLauncher.launch(Manifest.permission.CAMERA) },
                    onOpenViewer = { url ->
                        runCatching {
                            startActivity(Intent(Intent.ACTION_VIEW, Uri.parse(url)))
                        }
                    },
                )
            }
        }
    }

    override fun onStop() {
        // Camera access and the HTTP server are foreground-only by design.
        engine?.stop()
        super.onStop()
    }

    override fun onDestroy() {
        engine?.shutdown()
        engine = null
        super.onDestroy()
    }

    private fun hasCameraPermission(): Boolean =
        ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) ==
            PackageManager.PERMISSION_GRANTED
}
