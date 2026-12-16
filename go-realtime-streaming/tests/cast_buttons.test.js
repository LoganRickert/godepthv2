const assert = require("node:assert/strict");
const test = require("node:test");
const fs = require("node:fs");
const vm = require("node:vm");
const source = fs.readFileSync(__dirname + "/../browser-extension/player.js", "utf8");

for (const [hostname, pathname, next, previous] of [
  ["www.youtube.com", "/shorts/id", "navigation-button-down", "navigation-button-up"],
  ["www.youtube.com", "/watch", "ytp-next-button", "ytp-prev-button"],
  ["www.tiktok.com", "/foryou", "arrow-down", "arrow-up"]
]) {
  test(hostname + pathname + " toggles playback and switches videos without seeking", () => {
    let receive;
    const clicks = [];
    const video = {
      currentTime: 19, paused: false, readyState: 4, videoWidth: 540, videoHeight: 960,
      clientWidth: 540, clientHeight: 960, requestVideoFrameCallback() {}, addEventListener() {},
      pause() { this.paused = true; }, async play() { this.paused = false; }
    };
    const port = {
      onMessage: {addListener(fn) { receive = fn; }}, onDisconnect: {addListener() {}}, postMessage() {}
    };
    vm.runInNewContext(source, {
      location: {hostname, pathname}, chrome: {runtime: {connect: () => port}},
      performance: {now: () => 0}, setInterval() {},
      document: {
        createElement: () => ({getContext: () => ({drawImage() {}}), toDataURL: () => "data:,AA=="}),
        querySelectorAll: selector => selector === "video" ? [video] : [{
          getClientRects: () => [{}], getAttribute: () => null, querySelector: () => null,
          click() { clicks.push(selector); }
        }]
      }
    });
    receive({control:"toggle"});
    assert.equal(video.paused, true);
    receive({control:"toggle"});
    assert.equal(video.paused, false);
    receive({control:"next"});
    receive({control:"previous"});
    assert.ok(clicks[0].includes(next));
    assert.ok(clicks[1].includes(previous));
    assert.equal(video.currentTime, 19);
  });
}
