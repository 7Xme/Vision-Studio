package com.visionstudio.streamer.stream

import java.io.BufferedOutputStream
import java.io.IOException
import java.io.InputStream
import java.net.InetSocketAddress
import java.net.ServerSocket
import java.net.Socket
import java.util.Collections
import java.util.Locale
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Dependency-free MJPEG-over-HTTP server.
 *
 * Routes:
 *   /                HTML viewer page
 *   /stream          multipart/x-mixed-replace MJPEG (what the studio uses)
 *   /snapshot.jpg    newest frame as a single JPEG
 *   /status.json     JSON health payload for tooling
 */
class MjpegServer(
    val port: Int,
    private val hub: FrameHub,
    private val onClientCountChanged: (Int) -> Unit,
) {

    private val running = AtomicBoolean(false)
    private var serverSocket: ServerSocket? = null
    private var acceptThread: Thread? = null
    private val clients: MutableSet<Socket> =
        Collections.newSetFromMap(ConcurrentHashMap<Socket, Boolean>())

    val clientCount: Int
        get() = clients.size

    @Throws(IOException::class)
    fun start() {
        if (!running.compareAndSet(false, true)) {
            return
        }
        val socket = ServerSocket()
        socket.reuseAddress = true
        try {
            socket.bind(InetSocketAddress(port), 8)
        } catch (exc: IOException) {
            running.set(false)
            runCatching { socket.close() }
            throw exc
        }
        serverSocket = socket
        acceptThread = Thread({ acceptLoop(socket) }, "mjpeg-accept").apply {
            isDaemon = true
            start()
        }
    }

    fun stop() {
        running.set(false)
        runCatching { serverSocket?.close() }
        serverSocket = null
        val snapshot = synchronized(clients) { clients.toList() }
        snapshot.forEach { runCatching { it.close() } }
        clients.clear()
        onClientCountChanged(0)
        acceptThread = null
    }

    private fun acceptLoop(socket: ServerSocket) {
        while (running.get()) {
            val client = try {
                socket.accept()
            } catch (_: IOException) {
                break
            }
            clients.add(client)
            onClientCountChanged(clients.size)
            Thread({ serve(client) }, "mjpeg-client").apply {
                isDaemon = true
                start()
            }
        }
    }

    private fun serve(socket: Socket) {
        try {
            socket.tcpNoDelay = true
            socket.soTimeout = 5_000
            val input = socket.getInputStream()
            val output = BufferedOutputStream(socket.getOutputStream(), 32 * 1024)

            val requestLine = readLine(input) ?: return
            val parts = requestLine.split(' ')
            if (parts.size < 2) {
                respond(output, 400, "text/plain; charset=utf-8", "Bad request".toByteArray())
                return
            }
            val method = parts[0].uppercase(Locale.US)
            val path = parts[1].substringBefore('?')
            readHeaders(input)

            when (path) {
                "/", "/index.html" -> respond(
                    output,
                    200,
                    "text/html; charset=utf-8",
                    INDEX_HTML.toByteArray(Charsets.UTF_8),
                )

                "/stream", "/stream.mjpg", "/video" ->
                    serveStream(output, socket, headOnly = method == "HEAD")

                "/snapshot.jpg", "/snapshot" -> serveSnapshot(output)

                "/status.json" -> respond(
                    output,
                    200,
                    "application/json",
                    statusJson().toByteArray(Charsets.UTF_8),
                    extraHeaders = "Access-Control-Allow-Origin: *\r\nCache-Control: no-store\r\n",
                )

                "/favicon.ico" -> respond(output, 204, "image/x-icon", ByteArray(0))

                else -> respond(
                    output,
                    404,
                    "text/plain; charset=utf-8",
                    "Not found. Try /, /stream, /snapshot.jpg or /status.json".toByteArray(),
                )
            }
        } catch (_: IOException) {
            // Client disconnected or network changed: nothing to report.
        } finally {
            clients.remove(socket)
            onClientCountChanged(clients.size)
            runCatching { socket.close() }
        }
    }

    private fun serveStream(output: BufferedOutputStream, socket: Socket, headOnly: Boolean) {
        if (headOnly) {
            respond(output, 200, "multipart/x-mixed-replace; boundary=$BOUNDARY", ByteArray(0))
            return
        }
        socket.soTimeout = 0
        output.write(
            (
                "HTTP/1.1 200 OK\r\n" +
                    "Content-Type: multipart/x-mixed-replace; boundary=$BOUNDARY\r\n" +
                    "Cache-Control: no-store, no-cache, must-revalidate\r\n" +
                    "Pragma: no-cache\r\n" +
                    "Connection: close\r\n" +
                    "Access-Control-Allow-Origin: *\r\n\r\n"
                ).toByteArray()
        )
        output.flush()

        var lastSequence = -1L
        var lastFrameAt = System.currentTimeMillis()
        while (running.get() && !socket.isClosed) {
            val frame = hub.await(lastSequence, 1_000)
            if (frame == null) {
                // Close idle connections so clients can reconnect after a pause.
                if (System.currentTimeMillis() - lastFrameAt > IDLE_TIMEOUT_MS) {
                    break
                }
                continue
            }
            lastSequence = frame.sequence
            lastFrameAt = System.currentTimeMillis()
            output.write(
                (
                    "--$BOUNDARY\r\n" +
                        "Content-Type: image/jpeg\r\n" +
                        "Content-Length: ${frame.jpeg.size}\r\n" +
                        "X-Sequence: ${frame.sequence}\r\n\r\n"
                    ).toByteArray()
            )
            output.write(frame.jpeg)
            output.write(CRLF)
            output.flush()
        }
    }

    private fun serveSnapshot(output: BufferedOutputStream) {
        val frame = hub.await(-1L, 2_000) ?: hub.latest()
        if (frame == null) {
            respond(output, 503, "text/plain; charset=utf-8", "No frame captured yet".toByteArray())
            return
        }
        respond(
            output,
            200,
            "image/jpeg",
            frame.jpeg,
            extraHeaders = "Cache-Control: no-store\r\nAccess-Control-Allow-Origin: *\r\n",
        )
    }

    private fun statusJson(): String {
        val frame = hub.latest()
        val fps = hub.measuredFps()
        return buildString {
            append('{')
            append("\"streaming\":").append(hub.streaming).append(',')
            append("\"clients\":").append(clients.size).append(',')
            append("\"fps\":").append(String.format(Locale.US, "%.1f", fps)).append(',')
            append("\"width\":").append(frame?.width ?: 0).append(',')
            append("\"height\":").append(frame?.height ?: 0).append(',')
            append("\"sequence\":").append(frame?.sequence ?: 0).append(',')
            append("\"port\":").append(port)
            append('}')
        }
    }

    private fun respond(
        output: BufferedOutputStream,
        code: Int,
        contentType: String,
        body: ByteArray,
        extraHeaders: String = "",
    ) {
        val reason = when (code) {
            200 -> "OK"
            204 -> "No Content"
            400 -> "Bad Request"
            404 -> "Not Found"
            503 -> "Service Unavailable"
            else -> "OK"
        }
        val header = buildString {
            append("HTTP/1.1 ").append(code).append(' ').append(reason).append("\r\n")
            append("Content-Type: ").append(contentType).append("\r\n")
            append("Content-Length: ").append(body.size).append("\r\n")
            append("Connection: close\r\n")
            append(extraHeaders)
            append("\r\n")
        }
        output.write(header.toByteArray(Charsets.US_ASCII))
        if (body.isNotEmpty()) {
            output.write(body)
        }
        output.flush()
    }

    private fun readLine(input: InputStream): String? {
        val builder = StringBuilder()
        while (true) {
            val value = input.read()
            if (value == -1) {
                return if (builder.isEmpty()) null else builder.toString()
            }
            if (value == '\n'.code) {
                break
            }
            if (value != '\r'.code) {
                builder.append(value.toChar())
            }
            if (builder.length > 8_192) {
                return null
            }
        }
        return builder.toString()
    }

    private fun readHeaders(input: InputStream) {
        repeat(64) {
            val line = readLine(input) ?: return
            if (line.isEmpty()) {
                return
            }
        }
    }

    companion object {
        const val BOUNDARY = "visionframe"
        private const val IDLE_TIMEOUT_MS = 15_000L
        private val CRLF = "\r\n".toByteArray()

        private val INDEX_HTML = """
            <!doctype html>
            <html lang="en">
            <head>
            <meta charset="utf-8">
            <meta name="viewport" content="width=device-width,initial-scale=1">
            <title>Vision Studio Stream</title>
            <style>
            :root{color-scheme:dark}
            body{margin:0;background:#0b0f14;color:#e8eef4;font:14px/1.5 "Segoe UI",system-ui,sans-serif;display:flex;flex-direction:column;min-height:100vh}
            header{padding:16px 22px;border-bottom:1px solid #1c2733;display:flex;align-items:center;gap:12px;flex-wrap:wrap}
            h1{font-size:14px;letter-spacing:.16em;margin:0;text-transform:uppercase}
            .dot{width:8px;height:8px;border-radius:50%;background:#4cc9f0;box-shadow:0 0 10px #4cc9f0}
            main{flex:1;display:flex;align-items:center;justify-content:center;padding:22px}
            img{max-width:100%;max-height:72vh;border-radius:14px;border:1px solid #1c2733;background:#000}
            footer{padding:12px 22px;color:#7d8fa3;font-size:12px;border-top:1px solid #1c2733;display:flex;gap:18px;flex-wrap:wrap}
            a{color:#4cc9f0;text-decoration:none}
            .muted{color:#7d8fa3}
            </style>
            </head>
            <body>
            <header><span class="dot"></span><h1>Vision Studio Stream</h1><span class="muted" id="status">connecting…</span></header>
            <main><img src="/stream" alt="Live stream"></main>
            <footer>
              <span>Snapshot: <a href="/snapshot.jpg">/snapshot.jpg</a></span>
              <span>Status: <a href="/status.json">/status.json</a></span>
              <span id="detail"></span>
            </footer>
            <script>
            async function poll(){
              try{
                var r=await fetch('/status.json',{cache:'no-store'});
                var s=await r.json();
                document.getElementById('status').textContent=s.streaming?('live \u00b7 '+s.fps+' fps'):'idle';
                document.getElementById('detail').textContent=s.width+'\u00d7'+s.height+' \u00b7 '+s.clients+' viewer'+(s.clients===1?'':'s');
              }catch(e){
                document.getElementById('status').textContent='disconnected';
              }
            }
            poll();setInterval(poll,2000);
            </script>
            </body>
            </html>
        """.trimIndent()
    }
}
