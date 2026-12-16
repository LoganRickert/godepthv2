// 40 ms of 48 kHz stereo, signed little-endian PCM, prefixed with ASCII A.
class PCM extends AudioWorkletProcessor {
  constructor() {
    super();
    this.packet = new DataView(new ArrayBuffer(1 + 1920 * 4));
    this.packet.setUint8(0, 65);
    this.offset = 1;
  }
  process([channels]) {
    if (!channels.length) return true;
    for (let i = 0; i < channels[0].length; i++) {
      for (let c = 0; c < 2; c++) {
        const sample = (channels[c] || channels[0])[i];
        this.packet.setInt16(this.offset, Math.max(-1, Math.min(1, sample)) * 32767, true);
        this.offset += 2;
      }
      if (this.offset === this.packet.byteLength) {
        this.port.postMessage(this.packet.buffer);
        this.offset = 1;
      }
    }
    return true;
  }
}
registerProcessor("pcm", PCM);
