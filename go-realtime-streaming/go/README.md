# Go listener

Copy this folder to `/LKG/realtime-streaming/` on the Looking Glass Go. The host upload scripts do that over SSH. The same files can be copied from an SD card or USB stick.

Start the listener on the Go:

```bash
sh /LKG/realtime-streaming/start_listener.sh
```

Stop it:

```bash
sh /LKG/realtime-streaming/stop_listener.sh
```

`config.json` holds the bind address and the video, audio, and status ports. Playback opens the USB 3.5 mm adapter when its card id `Device` is present, and the HDMI headphone output `ahubhdmi` when the adapter is unplugged. Card numbers move, so the shipped config does not name one. Set `audio_device` in that file only when neither card is present.

The listener waits for a video connection. It stops the stock player only after a client connects and paints incoming frames. When the stream ends, it keeps the last frame for 30 seconds so the next clip can start without giving the panel back. If that hold expires, or `stop_listener.sh` signals the process, the stock player is restored. After a finished stream it keeps waiting until `stop_listener.sh` ends the process.

A standard Go already has Python, `/dev/fb0`, and `libturbojpeg`. These files do not change firmware.

## Side buttons

The listener accepts playback commands on the stock player's local datagram socket only while a stream is active. It leaves a live stock socket alone and releases its own socket when the stream ends. Firmware without this interface can still stream. The existing video TCP connection carries single-byte commands back to the host. No extra port or button service is needed.

To update, stop the listener, upload the new `go/` files, then start it again. Restart the desktop app and reload the browser extension for [playback controls](../README.md#go-side-buttons).

## Browser Cast and audio

The [browser extension](../browser-extension/README.md) connects to the desktop streamer. Install only the listener files on the Go. Checking **Browser Cast** on the computer leaves the Go available until the first video frame arrives. After you stop, the Go holds the last frame for 30 seconds. The computer remains ready for new casts as long as the checkbox stays enabled, even after the stock player resumes.

Video and audio use separate TCP connections on ports 8766 and 8767 by default. Playback follows the last painted frame. After startup, the listener tolerates brief drift and waits for three consecutive 40 ms chunks out of tolerance before correcting moderate drift. It skips a moderately late chunk only if a replacement is queued. A timing error of 240 ms or more triggers immediate correction.

The status response on port 8768 includes `audio_packets` received, `audio_played_bytes` written to the player, `audio_dropped` chunks, and `audio_error`. If packets arrive but playback stays silent, check the error and the listener log for a busy audio device. Ending a session releases the player even if audio was waiting for a video frame.

To apply listener changes, finish the cast, [stop the listener](../README.md#start-and-stop-the-listener), [upload the updated files](../README.md#upload-the-go-listener), then start it again.

## Optional lenticular painter

The two small shared libraries are built from `align.c` for little-endian ARM Cortex-A53 Linux. The listener loads the library that matches Python's pointer width and advertises `aligned_v1` on the status port only when the function loads. Standard JPEG and custom tables still use the existing copy path. Standard JPEG, aligned uses this painter with the ordinary JPEG tables. Hybrid mode also needs `scatter_tiles_v1` and `paint_residual_v1` from the same library. The listener advertises `hybrid_v1` only when both of those symbols load. An older library still receives ordinary full-frame JPEGs. If the library cannot load (including a no-execute media mount), use Custom tables only until a compatible library is available in an executable location.

Aligned packets use LKG1 type 4. The payload begins with two signed bytes for blue and red row displacements, followed by a full-size JPEG. The listener keeps offsets with the frame index while workers decode the JPEG in parallel. At paint time the native function reads blue and red from the offset rows with wraparound and takes green and X from the current row. It writes directly to the mapped framebuffer, including when the row stride has padding.

To reproduce the libraries with Zig 0.13.0, run in this directory:

```sh
zig cc -target arm-linux-gnueabihf -mcpu=cortex_a53 -O3 -fno-unwind-tables -fno-asynchronous-unwind-tables -fPIC -c align.c -o align32.o
zig ld.lld -shared -s --no-undefined align32.o -o align32.so
zig cc -target aarch64-linux-gnu -mcpu=cortex_a53 -O3 -fno-unwind-tables -fno-asynchronous-unwind-tables -fPIC -c align.c -o align64.o
zig ld.lld -shared -s --no-undefined align64.o -o align64.so
```

Run `python ../check_arm_painter.py` with NumPy, Unicorn and pyelftools to verify both binaries in emulation. Those packages are only needed for this development check.
