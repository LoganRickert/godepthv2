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

`config.json` holds the bind address, video port, audio port, status port, and audio device. Playback opens the USB 3.5 mm adapter when that card is present, and the HDMI headphone output when the adapter is unplugged. Edit that file on the media volume when those values need to change.

The listener waits for a video connection. It stops the stock player only after a client connects and paints incoming frames. When the stream ends, it keeps the last frame for 30 seconds so the next clip can start without giving the panel back. If that hold expires, or `stop_listener.sh` signals the process, the stock player is restored. After a finished stream it keeps waiting until `stop_listener.sh` ends the process.

A standard Go already has Python, `/dev/fb0`, and `libturbojpeg`. These files do not change firmware.
