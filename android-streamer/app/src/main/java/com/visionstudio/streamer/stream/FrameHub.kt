package com.visionstudio.streamer.stream

import android.os.SystemClock
import java.util.concurrent.TimeUnit
import java.util.concurrent.locks.ReentrantLock
import kotlin.concurrent.withLock

/** One encoded JPEG frame plus the sequence number it was published with. */
data class StreamFrame(
    val sequence: Long,
    val jpeg: ByteArray,
    val width: Int,
    val height: Int,
)

/**
 * Single-producer / many-consumer hand-off between the camera encoder and the
 * HTTP clients.  Only the newest frame is kept: a slow phone network must never
 * build a backlog of stale images.
 */
class FrameHub {

    private val lock = ReentrantLock()
    private val frameAvailable = lock.newCondition()
    private var frame: StreamFrame? = null
    private var sequence = 0L
    private val arrivalStamps = ArrayDeque<Long>()

    @Volatile
    var streaming: Boolean = false

    fun publish(jpeg: ByteArray, width: Int, height: Int) {
        val now = SystemClock.elapsedRealtime()
        lock.withLock {
            sequence += 1
            frame = StreamFrame(sequence, jpeg, width, height)
            arrivalStamps.addLast(now)
            while (arrivalStamps.size > 32) {
                arrivalStamps.removeFirst()
            }
            frameAvailable.signalAll()
        }
    }

    fun latest(): StreamFrame? = lock.withLock { frame }

    /** Blocks until a frame newer than [afterSequence] exists, or the timeout expires. */
    fun await(afterSequence: Long, timeoutMs: Long): StreamFrame? {
        var remainingNanos = TimeUnit.MILLISECONDS.toNanos(timeoutMs)
        lock.withLock {
            while (true) {
                val current = frame
                if (current != null && current.sequence > afterSequence) {
                    return current
                }
                if (remainingNanos <= 0L) {
                    return null
                }
                try {
                    remainingNanos = frameAvailable.awaitNanos(remainingNanos)
                } catch (_: InterruptedException) {
                    Thread.currentThread().interrupt()
                    return null
                }
            }
        }
    }

    /** Frames per second over the recent window (0 until two frames arrive). */
    fun measuredFps(): Float = lock.withLock {
        if (arrivalStamps.size < 2) {
            return 0f
        }
        val span = arrivalStamps.last() - arrivalStamps.first()
        if (span <= 0L) 0f else (arrivalStamps.size - 1) * 1000f / span
    }

    fun clear() {
        lock.withLock {
            frame = null
            arrivalStamps.clear()
        }
    }
}
