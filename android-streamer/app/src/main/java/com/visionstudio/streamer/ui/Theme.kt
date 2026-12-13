package com.visionstudio.streamer.ui

import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Typography
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.sp

/** Palette shared with the Windows studio so both apps feel like one product. */
object StudioColors {
    val Background = Color(0xFF0B0F14)
    val Surface = Color(0xFF111923)
    val SurfaceHigh = Color(0xFF16202C)
    val Border = Color(0xFF1E2A38)
    val Accent = Color(0xFF4CC9F0)
    val AccentSoft = Color(0xFF1B3A47)
    val Success = Color(0xFF39D98A)
    val Warning = Color(0xFFF5B454)
    val Danger = Color(0xFFFF6B6B)
    val Text = Color(0xFFE8EEF4)
    val Muted = Color(0xFF8CA0B3)
}

private val Palette = darkColorScheme(
    primary = StudioColors.Accent,
    onPrimary = Color(0xFF04141C),
    primaryContainer = StudioColors.AccentSoft,
    onPrimaryContainer = StudioColors.Accent,
    secondary = StudioColors.Success,
    onSecondary = Color(0xFF04140C),
    background = StudioColors.Background,
    onBackground = StudioColors.Text,
    surface = StudioColors.Surface,
    onSurface = StudioColors.Text,
    surfaceVariant = StudioColors.SurfaceHigh,
    onSurfaceVariant = StudioColors.Muted,
    outline = StudioColors.Border,
    outlineVariant = StudioColors.Border,
    error = StudioColors.Danger,
    onError = Color(0xFF1A0505),
)

private val StudioTypography = Typography(
    titleLarge = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.SemiBold,
        fontSize = 22.sp,
        letterSpacing = (-0.2).sp,
    ),
    titleMedium = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.SemiBold,
        fontSize = 15.sp,
    ),
    bodyMedium = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.Normal,
        fontSize = 13.sp,
        lineHeight = 19.sp,
    ),
    bodySmall = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.Normal,
        fontSize = 12.sp,
        lineHeight = 17.sp,
    ),
    labelSmall = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.Medium,
        fontSize = 10.sp,
        letterSpacing = 1.4.sp,
    ),
)

@Composable
fun VisionTheme(content: @Composable () -> Unit) {
    MaterialTheme(
        colorScheme = Palette,
        typography = StudioTypography,
        content = content,
    )
}
