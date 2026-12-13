package com.visionstudio.streamer.camera

import android.graphics.Bitmap
import android.graphics.Matrix
import androidx.camera.core.ImageProxy
import java.io.ByteArrayOutputStream

/** Copies an RGBA_8888 [ImageProxy] into a row-stride-corrected [Bitmap]. */
fun ImageProxy.toArgbBitmap(): Bitmap {
    val plane = planes[0]
    val pixelStride = plane.pixelStride
    val rowStride = plane.rowStride
    val rowPadding = rowStride - pixelStride * width
    val paddedWidth = width + rowPadding / pixelStride
    val padded = Bitmap.createBitmap(paddedWidth, height, Bitmap.Config.ARGB_8888)
    padded.copyPixelsFromBuffer(plane.buffer)
    if (paddedWidth == width) {
        return padded
    }
    val cropped = Bitmap.createBitmap(padded, 0, 0, width, height)
    padded.recycle()
    return cropped
}

/** Returns this bitmap rotated clockwise, or the same instance for 0°. */
fun Bitmap.rotated(degrees: Int): Bitmap {
    if (degrees % 360 == 0) {
        return this
    }
    val matrix = Matrix().apply { postRotate(degrees.toFloat()) }
    return Bitmap.createBitmap(this, 0, 0, width, height, matrix, true)
}

fun Bitmap.scaledToWidth(targetWidth: Int): Bitmap {
    if (width <= targetWidth) {
        return this
    }
    val ratio = targetWidth.toFloat() / width
    val targetHeight = (height * ratio).toInt().coerceAtLeast(1)
    return Bitmap.createScaledBitmap(this, targetWidth, targetHeight, true)
}

fun Bitmap.toJpeg(quality: Int): ByteArray? {
    val buffer = ByteArrayOutputStream()
    return if (compress(Bitmap.CompressFormat.JPEG, quality.coerceIn(40, 95), buffer)) {
        buffer.toByteArray()
    } else {
        null
    }
}
