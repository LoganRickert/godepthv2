const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const read = name => fs.readFileSync(__dirname + "/../browser-extension/" + name, "utf8");

test("extension has no tab capture or persistent site access", () => {
  const manifest = JSON.parse(read("manifest.json"));
  assert.deepEqual(manifest.permissions.sort(), ["activeTab", "contextMenus", "scripting"]);
  assert.equal(manifest.host_permissions, undefined);
  assert.equal(manifest.content_scripts, undefined);
});

async function start(blocked, muted = false, loseTrack = false, scroll = false) {
  let stop, selected, closed, processor, watch, now = 0;
  const location = {pathname: "/shorts/first"};
  const messages = [];
  const track = {readyState: "live", stop() { this.readyState = "ended"; }};
  const stream = {getVideoTracks: () => [], getAudioTracks: () => [track], getTracks: () => [track]};
  const video = {
    muted, readyState: 4, currentTime: 0, playbackRate: 1, paused: false,
    addEventListener(name, fn) { this[name] = fn; },
    removeEventListener(name, fn) { if (this[name] === fn) delete this[name]; },
    getBoundingClientRect() { return {top:0, left:0, bottom:this.clientHeight, right:this.clientWidth}; },
    videoWidth: 1920, videoHeight: 1080, clientWidth: 800, clientHeight: 450,
    requestVideoFrameCallback() {}, cancelVideoFrameCallback() {},
    captureStream() {
      if (blocked) throw Error("blocked");
      return stream;
    }
  };
  const other = {...video, clientWidth: 120, captureStream() { throw Error("wrong player"); }};
  const canvas = {getContext: () => ({drawImage() {}}), toDataURL: () => "data:,AA=="};
  const port = {
    onDisconnect: {addListener(fn) { stop = fn; }}, onMessage: {addListener() {}},
    postMessage(message) { messages.push(message); }
  };
  class AudioContext {
    state = "running";
    audioWorklet = {addModule: async () => {}};
    createMediaStreamSource(stream) {
      selected = stream.tracks;
      return {connect() {}, disconnect() {}};
    }
    resume() {}
    close() { closed = true; }
  }
  class AudioWorkletNode {
    constructor() { processor = this; this.port = {}; }
    connect() {}
    disconnect() {}
  }
  vm.runInNewContext(read("player.js"), {
    AudioContext, AudioWorkletNode, btoa, MediaStream: class {constructor(tracks) {this.tracks = tracks;}},
    location, innerWidth: 1280, innerHeight: 720,
    chrome: {runtime: {connect: () => port, getURL: name => name}},
    setInterval(fn, ms) { if (ms < 1000) watch = fn; }, clearInterval() {}, performance: {now: () => now},
    document: {querySelectorAll: () => [other, video], createElement: () => canvas}
  });
  await new Promise(setImmediate);
  assert.equal(video.muted, muted);
  if (!blocked) {
    assert.equal(selected.length, 1);
    assert.equal(selected[0], track);
    let PCM;
    vm.runInNewContext(read("pcm.js"), {
      AudioWorkletProcessor: class {}, registerProcessor(name, ctor) { PCM = ctor; }
    });
    const pcm = new PCM();
    pcm.port = {postMessage(data) { processor.port.onmessage({data}); }};
    pcm.process([[new Float32Array(1920), new Float32Array(1920)]]);
    const packet = Buffer.from(messages.find(m => m.pcm).pcm, "base64");
    assert.equal(packet.length, 7681);
    assert.equal(packet[0], 65);
    assert.equal(video.muted, true);
    assert.equal(other.muted, muted);
    if (scroll) {
      const advance = async () => {
        now += 1200;
        watch();
        await new Promise(setImmediate);
      };
      function replaceTrack(target) {
        const fresh = {...track, readyState: "live"};
        target.captureStream = () => ({...stream, getTracks: () => [fresh], getAudioTracks: () => [fresh]});
        return fresh;
      }
      // Same element and URL for the media blob, different Shorts page.
      const second = replaceTrack(video);
      location.pathname = "/shorts/second";
      await advance();
      assert.equal(selected[0], second);
      assert.equal(track.readyState, "ended");
      assert.equal(video.muted, muted);
      const transmit = () => processor.port.onmessage({data: new ArrayBuffer(7681)});
      transmit();
      assert.equal(video.muted, true);
      // YouTube may reset mute after the replacement audio starts.
      video.muted = false;
      video.volumechange();
      assert.equal(video.muted, true);
      // A track can end without replacing the element or navigating.
      second.stop();
      const third = replaceTrack(video);
      await advance();
      assert.equal(selected[0], third);
      transmit();
      // The previous video keeps playing offscreen during a swipe.
      video.getBoundingClientRect = () => ({top:-600,bottom:-150,left:0,right:800});
      const fourth = replaceTrack(other);
      await advance();
      assert.equal(selected[0], fourth);
      assert.equal(third.readyState, "ended");
      assert.equal(video.muted, muted);
      transmit();
      assert.equal(other.muted, true);
      assert.equal(video.volumechange, undefined);
      other.muted = false;
      transmit();
      assert.equal(other.muted, true);
      assert.equal(messages.filter(m => m.pcm).length, 5);
    }
    if (loseTrack) {
      track.stop();
      stream.onremovetrack();
      assert.equal(video.muted, muted);
    }
    stop();
    assert.equal(track.readyState, "ended");
    assert.equal(closed, true);
    assert.equal(video.volumechange, undefined);
    assert.equal(other.volumechange, undefined);
    assert.equal(other.muted, muted);
    assert.equal(video.muted, muted);
  } else {
    assert.ok(messages.some(m => m.videoOnly));
    assert.ok(messages.some(m => m.jpeg));
    assert.ok(!messages.some(m => m.pcm));
    stop();
  }
}
test("only the chosen video supplies 40 ms PCM packets and is released on stop", () => start(false));
test("previously muted player remains muted after disconnect", () => start(false, true));
test("losing the audio track restores local playback", () => start(false, false, true));
test("blocked player audio leaves video available", () => start(true));

test("Shorts follow reused players, ended tracks and visible replacement players", () => start(false, false, false, true));
