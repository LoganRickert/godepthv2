const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const {test} = require("node:test");
const source = fs.readFileSync(__dirname + "/../browser-extension/player.js", "utf8");

function simulate(fps, rate = 1) {
  let next, ack, sent = 0;
  const video = {
    readyState: 4, currentTime: 0, playbackRate: rate,
    addEventListener() {}, removeEventListener() {},
    getBoundingClientRect() { return {top:0, left:0, bottom:this.clientHeight, right:this.clientWidth}; },
    videoWidth: 1920, videoHeight: 1080, clientWidth: 800, clientHeight: 450,
    requestVideoFrameCallback(fn) { next = fn; }
  };
  const canvas = {getContext: () => ({drawImage() {}}), toDataURL: () => "data:,AA=="};
  const port = {
    onDisconnect: {addListener() {}}, onMessage: {addListener(fn) { ack = fn; }},
    postMessage(message) { if (message.jpeg) sent++; }
  };
  vm.runInNewContext(source, {
    location: {pathname: "/watch"}, innerWidth: 1280, innerHeight: 720,
    chrome: {runtime: {connect: () => port}}, setInterval() {}, performance: {now: () => 0},
    document: {querySelectorAll: () => [video], createElement: () => canvas}
  });
  let acknowledged = 0;
  for (let i = 1; i < fps * 10 * rate; i++) {
    if (acknowledged < sent && i % 7 !== 0) {
      while (acknowledged < sent) { ack("ack"); acknowledged++; }
    }
    const arrival = 1000 * i / (fps * rate) + (i % 2 ? 7 : -7);
    next(arrival, {mediaTime: Math.round(1000 * i / fps) / 1000});
  }
  return sent;
}

for (const fps of [20, 23.976, 24, 25, 30, 60]) {
  test(fps + " fps with callback jitter and delayed acknowledgements", () => {
    assert.equal(simulate(fps), Math.ceil(Math.min(fps, 24) * 10));
  });
}
test("playback speed changes effective frame rate", () => {
  assert.equal(simulate(30, 0.5), 150);
  assert.equal(simulate(30, 2), 240);
});
