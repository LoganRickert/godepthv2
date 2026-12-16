# Cast to Looking Glass Go

Use the cube icon in desktop Chrome 116+ or a corresponding Edge release to send a playing video to the [Go Realtime Streamer](../README.md). The computer generates the hologram and sends it to the Go. The extension has its own toolbar button and context menu. The Go will not appear in Chrome's or YouTube's Google Cast device list.

## Set up once

1. [Install the host packages](../README.md#install) on the browser computer. For an existing installation, activate the streamer environment and run `python -m pip install -e .` from `go-realtime-streaming` to pick up the WebSocket dependency. Restart the GUI after updating.
2. [Upload the listener](../README.md#upload-the-go-listener) to the Go and [start it](../README.md#start-and-stop-the-listener).
3. Open `chrome://extensions` or `edge://extensions`. Enable **Developer mode**, choose **Load unpacked**, and select `go-realtime-streaming/browser-extension`, the folder containing `manifest.json`. Pin the cube icon.
4. In the [streamer GUI](../README.md#gui), select your Go and its [calibration file](../README.md#calibration). Check **Browser Cast**. The button changes to **Cast ready** automatically.

After updating extension files, click **Reload** on the extensions page. If a cast is active, stop it first.

## Start and stop

Play a video in the foreground tab. Click the cube icon or right-click the page and choose **Cast to Looking Glass Go**. On YouTube, right-click outside the player if YouTube's own menu appears. **ON** means capture is active. On YouTube Shorts, scroll to the next video without restarting the cast. The extension follows the visible player and reconnects its audio when the source changes. Use the video site's controls to pause, seek, or resume.

Click the cube again or press **Stop** in the GUI to end the cast. Leave **Browser Cast** checked. The next video starts with one click, even if the Go has already returned to its stock player. Uncheck **Browser Cast** to stop listening.

## Go side buttons

With an updated Go listener and desktop streamer, **Play/Pause** controls the current video. **Next** and **Back** request the next or previous video on YouTube, Shorts, or TikTok. They never seek within a clip. Feed navigation depends on the controls available on the page. Some pages block scripted playback or have no previous button. If navigation reloads the page, click the cube again to reconnect.

## Troubleshooting

| Symptom | What to do |
| --- | --- |
| **!** on the cube | Click the icon to see the error and suggested steps. Expand **Error details** for the original message. Choose **Retry on this tab** after fixing it, or **Dismiss** to clear the badge. |
| No devices found | Close the native Cast picker and click the extension's cube icon. |
| Cannot reach the streamer | Confirm the GUI is running on this computer and shows **Cast ready**. Only one streamer can listen on local port 18765. |
| **Cast ready** but the Go stays blank | Check the selected Go address and the GUI status bar. The button indicates local readiness. The Go listener must also be running. |
| No video or a protected video error | Open the video on its own page and press Play. The extension reads the playing video with the largest visible area in the top-level page. Embedded frames, protected media, and some cross-origin players may be inaccessible. |
| Picture cropped or preview unchanged | The default **Zoom** of **1.00** fits the entire video. Click **Fit to height** beside **Zoom** during a cast to fill the panel vertically and use **X Position** to pan when the sides are cropped. The GUI preview shows the last local file. |
| Low frame rate | Keep the tab visible. Compare Sender FPS, Go In, and Painted FPS in the GUI. Capture targets 24 FPS and depends on the source frame rate. |
| Silent or choppy audio | Hover over the cube to check for video-only mode. Check the streamer volume and Audio Packets. See [Go audio diagnostics](../go/README.md#browser-cast-and-audio) if packets arrive but playback fails. |

## Capture and connections

The extension reads video frames from the player, excluding the surrounding page. Audio comes from that same video element via `captureStream()`. Other players and tab sounds are excluded. If the player does not expose usable audio, the extension can continue with video only. Some sites may provide a silent track. The extension mutes only the selected player locally when audio transmission starts and restores its previous mute setting when casting stops or the audio track disappears. Video-only mode leaves local sound unchanged. Use the streamer volume to adjust sound on the Go. Pausing holds the last frame. Closing the source tab or reloading the page ends capture. With Browser Cast still checked, start another cast directly from the next video tab.

The extension uses `activeTab` and `scripting` to run the player code on demand, plus `contextMenus` for right-click casting. It requests no permanent site access or tab capture permission. The manifest exposes only the bundled `pcm.js` audio worklet to HTTP and HTTPS pages so the player can load it. It sends JPEG frames up to 960 pixels on the long side and 48 kHz stereo PCM over a WebSocket to `127.0.0.1:18765`. The desktop streamer sends video and audio to the Go over separate TCP connections. Keep the WebSocket on loopback. The manifest public key keeps the extension ID stable for the browser origin check, but local programs can forge that origin.
