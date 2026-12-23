const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const source = fs.readFileSync(require('node:path').join(__dirname, '../webapp/static/app.js'), 'utf8');
const section = source.slice(source.indexOf('const localAudio'), source.indexOf('// ── Flashcard drawer'));

function fixture({available = true, microphone = 'ok', samples = 16000, response = {transcript: 'hello there', language: 'en', duration_s: 1}} = {}) {
  const elements = new Map();
  const document = {getElementById(id) {
    if (!elements.has(id)) elements.set(id, {
      id, textContent: '', value: '', files: [], disabled: false, classes: new Set(['hidden']),
      classList: {add(name) {elements.get(id).classes.add(name);}, remove(name) {elements.get(id).classes.delete(name);}},
      addEventListener(type, callback) {this[type] = callback;},
    });
    return elements.get(id);
  }};
  const sent = [];
  const tracks = [{stopped: false, stop() {this.stopped = true;}}];
  class MediaRecorder {
    constructor(stream) {this.stream = stream; this.state = 'inactive'; this.mimeType = 'audio/webm';}
    start() {this.state = 'recording';}
    stop() {this.state = 'inactive'; this.ondataavailable({data: {size: 10, type: 'audio/webm'}}); return this.onstop();}
  }
  class Blob {
    constructor(parts, options) {this.parts = parts; this.type = options?.type;}
    async arrayBuffer() {return this.parts[0] instanceof ArrayBuffer ? this.parts[0] : new ArrayBuffer(8);}
  }
  class AudioContext {async decodeAudioData() {return {duration: samples / 16000};} close() {}}
  class OfflineAudioContext {
    constructor(channels, frames, rate) {assert.equal(channels, 1); assert.equal(rate, 16000); this.frames = frames; this.destination = {};}
    createBufferSource() {return {connect() {}, start() {}}}
    async startRendering() {const data = new Float32Array(this.frames).fill(0.5); data[0] = -2; return {getChannelData: () => data};}
  }
  const context = vm.createContext({
    document, Blob, MediaRecorder, AudioContext, OfflineAudioContext, Uint8Array, ArrayBuffer, DataView, Float32Array, Math,
    String, Boolean, Error, Promise, btoa: x => x, setTimeout: () => 1, clearTimeout() {},
    _srcCode: '', _speechSource: null, _allLangs: [{code: 'en', name: 'English'}],
    srcPicker: {setLabel(code) {context._srcCode = code;}},
    navigator: {mediaDevices: {getUserMedia: async constraints => {
      assert.equal(constraints.audio.noiseSuppression, false);
      if (microphone !== 'ok') throw new Error(microphone);
      return {getTracks: () => tracks};
    }}},
    api: async () => ({available, language: 'en', message: 'Local status', format: 'PCM WAV'}),
    fetch: async (url, options) => {
      assert.equal(url, '/api/transcribe');
      assert.equal(options.headers['Content-Type'], 'audio/wav');
      sent.push(options.body);
      return {ok: !response.error, json: async () => response};
    },
  });
  vm.runInContext(section + '\nthis.encodeWav = encodeWav;', context);
  return {elements, context, sent, tracks};
}

(async () => {
  // The WAV header the server's reader expects: PCM, mono, 16 kHz, 16-bit; samples are clamped.
  let test = fixture();
  const wav = new DataView(test.context.encodeWav(new Float32Array([0, 1, -1, 3]), 16000));
  const tag = offset => String.fromCharCode(...[0, 1, 2, 3].map(i => wav.getUint8(offset + i)));
  assert.equal(tag(0), 'RIFF'); assert.equal(tag(8), 'WAVE'); assert.equal(tag(36), 'data');
  assert.equal(wav.getUint16(20, true), 1); assert.equal(wav.getUint16(22, true), 1);
  assert.equal(wav.getUint32(24, true), 16000); assert.equal(wav.getUint16(34, true), 16);
  assert.equal(wav.getUint32(40, true), 8);
  assert.deepEqual([1, 2, 3].map(i => wav.getInt16(44 + i * 2, true)), [32767, -32768, 32767]);

  // Record, stop, and the local model's transcript lands in the box with the save button.
  await Promise.resolve(); await Promise.resolve();
  const mic = test.elements.get('mic-btn');
  await mic.click();
  assert.equal(mic.classes.has('recording'), true);
  assert.match(test.elements.get('mic-status').textContent, /local model/);
  await mic.click();
  // While the first recording is being transcribed, the button can't start another.
  assert.equal(mic.disabled, true);
  await mic.click();
  assert.match(test.elements.get('mic-status').textContent, /Still transcribing/);
  for (let i = 0; i < 50; i++) await Promise.resolve();
  assert.equal(mic.disabled, false);
  assert.equal(test.sent.length, 1);
  assert.equal(test.sent[0].type, 'audio/wav');
  assert.equal(test.elements.get('main-input').value, 'hello there');
  assert.equal(test.context._speechSource.method, 'local_ctc');
  assert.equal(test.tracks[0].stopped, true);
  assert.equal(test.elements.get('save-correction').classes.has('hidden'), false);
  assert.match(test.elements.get('mic-status').textContent, /fix any mistakes/);

  // A refused microphone, a model that isn't installed, and a too-short recording are reported, not hidden.
  test = fixture({microphone: 'not-allowed'});
  await Promise.resolve(); await Promise.resolve();
  await test.elements.get('mic-btn').click();
  assert.match(test.elements.get('mic-status').textContent, /Microphone unavailable: not-allowed/);
  assert.equal(test.elements.get('mic-status').classes.has('hidden'), false);
  test = fixture({available: false});
  await Promise.resolve(); await Promise.resolve();
  await test.elements.get('mic-btn').click();
  assert.match(test.elements.get('mic-status').textContent, /not available/);
  assert.equal(test.sent.length, 0);
  test = fixture({samples: 100});
  await Promise.resolve(); await Promise.resolve();
  await test.elements.get('mic-btn').click();
  await test.elements.get('mic-btn').click();
  for (let i = 0; i < 50; i++) await Promise.resolve();
  assert.match(test.elements.get('mic-status').textContent, /too short/);
  assert.equal(test.sent.length, 0);
  console.log('Microphone checks passed: local recording, WAV format, errors and no browser speech service.');
})().catch(error => {console.error(error); process.exitCode = 1;});
