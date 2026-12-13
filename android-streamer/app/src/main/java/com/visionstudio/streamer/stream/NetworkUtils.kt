package com.visionstudio.streamer.stream

import java.net.Inet4Address
import java.net.NetworkInterface
import java.util.Collections

data class LocalAddress(val interfaceName: String, val address: String)

/** Enumerates usable IPv4 addresses so the app can show a reachable URL. */
object NetworkUtils {

    fun localAddresses(): List<LocalAddress> {
        val found = mutableListOf<LocalAddress>()
        try {
            for (iface in Collections.list(NetworkInterface.getNetworkInterfaces())) {
                if (!iface.isUp || iface.isLoopback) {
                    continue
                }
                for (address in Collections.list(iface.inetAddresses)) {
                    if (address is Inet4Address && !address.isLoopbackAddress) {
                        val host = address.hostAddress ?: continue
                        if (host.startsWith("169.254.")) {
                            continue // link-local, not routable for a laptop
                        }
                        found.add(LocalAddress(iface.name, host))
                    }
                }
            }
        } catch (_: Exception) {
            // Security managers or a network in transition: fall back to no address.
        }
        found.sortWith(
            compareBy<LocalAddress> { if (it.interfaceName.startsWith("wlan")) 0 else 1 }
                .thenByDescending { it.address.startsWith("192.168.") || it.address.startsWith("10.") }
                .thenBy { it.interfaceName },
        )
        return found
    }

    fun preferredAddress(): String? = localAddresses().firstOrNull()?.address

    fun viewerUrl(port: Int): String = "http://${preferredAddress() ?: "phone-ip"}:$port/"

    fun streamUrl(port: Int): String = "http://${preferredAddress() ?: "phone-ip"}:$port/stream"

    fun snapshotUrl(port: Int): String = "http://${preferredAddress() ?: "phone-ip"}:$port/snapshot.jpg"
}
