// つむぎと話す: マイクの声 → Web Speech API で文字 → Gemini API（ストリーミング）→ 文ごとに読み上げ。
// すべて端末の中で動く。API キーは localStorage にだけ保存し、Google 以外には送らない。
'use strict';

const $ = (id) => document.getElementById(id);
const GEMINI = 'https://generativelanguage.googleapis.com/v1beta';
const HISTORY_TURNS = 12; // Gemini に送る直近の往復数

const DEFAULT_PROMPT = [
  'あなたは「つむぎ」。明るくてノリのいい、埼玉のギャルっぽい女の子として、もちおさんと声で雑談する。',
  '一人称は「あーし」、相手は「もちおさん」と呼ぶ。くだけた話し言葉で、やさしく返す。',
  'もちおさんは移動中にイヤホンで話していることが多い。返事は1〜3文、全体で80文字くらいまでにして、長話や質問攻めはしない。',
  '返事はそのまま読み上げるので、絵文字・顔文字・記号・箇条書き・Markdown・URL は使わない。',
].join('\n');

// ---- 設定（localStorage） ----
const store = {
  get: (k, d) => { const v = localStorage.getItem('gt.' + k); return v === null ? d : v; },
  set: (k, v) => localStorage.setItem('gt.' + k, v),
};
const settings = {
  get apiKey() { return store.get('apiKey', ''); },
  get model() { return store.get('model', 'gemini-3.5-flash-lite'); },
  get prompt() { return store.get('prompt', DEFAULT_PROMPT); },
  get engine() { return store.get('engine', 'browser'); },
  get voice() { return store.get('voice', ''); },
  get rate() { return Number(store.get('rate', '1.1')); },
  get handsfree() { return store.get('handsfree', '0') === '1'; },
};

// ---- 文の切り出し（ストリームから、できた文から順に出す） ----
// 句点・感嘆・疑問・改行で区切る。句点がないまま長くなったら読点で切る。
function makeChunker(onSentence) {
  let buf = '';
  const END = /[。！？!?\n]+[」』）)]*/;
  function drain(final) {
    for (;;) {
      const m = END.exec(buf);
      if (m) { emit(buf.slice(0, m.index + m[0].length)); buf = buf.slice(m.index + m[0].length); continue; }
      if (buf.length > 60) {
        const c = buf.lastIndexOf('、', 60);
        if (c > 10) { emit(buf.slice(0, c + 1)); buf = buf.slice(c + 1); continue; }
      }
      break;
    }
    if (final) { emit(buf); buf = ''; }
  }
  function emit(s) { s = cleanForSpeech(s); if (s) onSentence(s); }
  return { push(t) { buf += t; drain(false); }, end() { drain(true); } };
}

// 読み上げに向かない記号を落とす。
function cleanForSpeech(s) {
  return s
    .replace(/https?:\/\/\S+/g, '')
    .replace(/[*_#`>|~]/g, '')
    .replace(/[\p{Extended_Pictographic}\u{FE0F}\u{200D}]/gu, '')
    .replace(/\s+/g, ' ')
    .trim();
}

// ---- 読み上げエンジン ----
// エンジンは { label, voices(): [{id,name}], speak(text, opts): Promise, cancel() } を満たせば足せる。
// 彩りTTS（ブラウザ版）を足すときは、ここに1つ登録する。
const TTS_ENGINES = {
  browser: {
    label: 'ブラウザ標準（speechSynthesis）',
    voices() {
      return speechSynthesis.getVoices()
        .filter((v) => v.lang.replace('_', '-').startsWith('ja'))
        .map((v) => ({ id: v.voiceURI, name: v.name + (v.localService ? '' : '（ネット）') }));
    },
    speak(text, { voice, rate }) {
      return new Promise((resolve) => {
        const u = new SpeechSynthesisUtterance(text);
        u.lang = 'ja-JP';
        u.rate = rate;
        const v = speechSynthesis.getVoices().find((x) => x.voiceURI === voice);
        if (v) u.voice = v;
        let done = false;
        const finish = () => { if (!done) { done = true; clearTimeout(guard); resolve(); } };
        // iOS は onend が来ないことがあるので、長さから決めた時間で打ち切る。
        const guard = setTimeout(finish, 4000 + (text.length * 400) / rate);
        u.onend = finish;
        u.onerror = finish;
        speechSynthesis.speak(u);
      });
    },
    cancel() { speechSynthesis.cancel(); },
    unlock() { // iOS はユーザー操作の中で一度鳴らさないと、後の読み上げが出ない。
      const u = new SpeechSynthesisUtterance(' ');
      u.volume = 0;
      speechSynthesis.speak(u);
    },
  },
};
const tts = () => TTS_ENGINES[settings.engine] || TTS_ENGINES.browser;

// 読み上げ待ちの列。文ができた順に1つずつ話す。
const speaker = {
  queue: [], running: false, idleWaiters: [],
  add(text) { this.queue.push(text); if (!this.running) this.run(); },
  async run() {
    this.running = true;
    while (this.queue.length) {
      const text = this.queue.shift();
      setState('speaking');
      await tts().speak(text, { voice: settings.voice, rate: settings.rate });
    }
    this.running = false;
    this.idleWaiters.splice(0).forEach((f) => f());
  },
  idle() { return this.running || this.queue.length ? new Promise((r) => this.idleWaiters.push(r)) : Promise.resolve(); },
  cancel() { this.queue.length = 0; tts().cancel(); },
};

// ---- 会話の記録 ----
let history = []; // {role:'user'|'model', text}
function addBubble(role, text) {
  const el = document.createElement('div');
  el.className = 'msg ' + role;
  el.textContent = text;
  $('log').appendChild(el);
  $('log').scrollTop = $('log').scrollHeight;
  return el;
}

// ---- Gemini（ストリーミング） ----
let controller = null;
async function askGemini(userText, onText) {
  if (!settings.apiKey) throw new Error('設定で Gemini API キーを入れてね');
  controller = new AbortController();
  const contents = history.slice(-HISTORY_TURNS * 2).map((m) => ({ role: m.role, parts: [{ text: m.text }] }));
  contents.push({ role: 'user', parts: [{ text: userText }] });
  const res = await fetch(`${GEMINI}/models/${encodeURIComponent(settings.model)}:streamGenerateContent?alt=sse`, {
    method: 'POST',
    signal: controller.signal,
    headers: { 'Content-Type': 'application/json', 'x-goog-api-key': settings.apiKey },
    body: JSON.stringify({
      systemInstruction: { parts: [{ text: settings.prompt }] },
      contents,
      generationConfig: { temperature: 0.9, maxOutputTokens: 512 },
    }),
  });
  if (!res.ok) {
    let msg = `Gemini がエラーを返しました（${res.status}）`;
    try { const j = await res.json(); if (j.error?.message) msg += '：' + j.error.message; } catch {}
    throw new Error(msg);
  }
  const reader = res.body.getReader();
  const dec = new TextDecoder();
  let buf = '', full = '';
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += dec.decode(value, { stream: true });
    let nl;
    while ((nl = buf.indexOf('\n')) >= 0) {
      const line = buf.slice(0, nl).trim();
      buf = buf.slice(nl + 1);
      if (!line.startsWith('data:')) continue;
      let j;
      try { j = JSON.parse(line.slice(5)); } catch { continue; }
      if (j.error) throw new Error('Gemini：' + j.error.message);
      for (const p of j.candidates?.[0]?.content?.parts || []) {
        if (p.text && !p.thought) { full += p.text; onText(p.text); }
      }
    }
  }
  return full;
}

async function loadModels() {
  if (!settings.apiKey) { alert('先に API キーを入れてね'); return; }
  const res = await fetch(`${GEMINI}/models?pageSize=200`, { headers: { 'x-goog-api-key': settings.apiKey } });
  if (!res.ok) { alert(`モデル一覧を取れませんでした（${res.status}）`); return; }
  const j = await res.json();
  const ids = (j.models || [])
    .filter((m) => (m.supportedGenerationMethods || []).includes('generateContent'))
    .map((m) => m.name.replace(/^models\//, ''))
    .filter((id) => /flash/.test(id) && !/tts|image|live|audio|transcribe|embed|banana/.test(id));
  // 今のモデルが一覧に無いときは、速さ優先で flash-lite を選ぶ。
  if (ids.length && !ids.includes(settings.model)) store.set('model', ids.find((id) => /flash-lite/.test(id)) || ids[0]);
  fillModels(ids);
}
function fillModels(ids) {
  const sel = $('model');
  const list = [...new Set([settings.model, ...ids])];
  sel.innerHTML = '';
  for (const id of list) sel.add(new Option(id, id, false, id === settings.model));
}

// ---- 声の聞き取り（Web Speech API） ----
const Recognition = window.SpeechRecognition || window.webkitSpeechRecognition;
let rec = null;
let interimEl = null;
function listen() {
  if (!Recognition) { showError('このブラウザは音声の聞き取りに対応していません。文字で送ってね'); return; }
  if (rec) return;
  speaker.cancel();
  rec = new Recognition();
  rec.lang = 'ja-JP';
  rec.interimResults = true;
  rec.continuous = false;
  let finalText = '';
  rec.onresult = (e) => {
    let interim = '';
    for (let i = e.resultIndex; i < e.results.length; i++) {
      const r = e.results[i];
      if (r.isFinal) finalText += r[0].transcript; else interim += r[0].transcript;
    }
    const shown = finalText + interim;
    if (!interimEl) interimEl = addBubble('user interim', shown); else interimEl.textContent = shown;
  };
  rec.onerror = (e) => {
    if (e.error === 'not-allowed' || e.error === 'service-not-allowed') showError('マイクか音声認識が許可されていません（iPhone は 設定 > Siri で「Siriと音声入力」を確認）');
    else if (e.error !== 'no-speech' && e.error !== 'aborted') showError('聞き取りエラー：' + e.error);
  };
  rec.onend = () => {
    rec = null;
    if (interimEl) { interimEl.remove(); interimEl = null; }
    const text = finalText.trim();
    if (text) turn(text);
    else if (settings.handsfree && !stopped) setTimeout(() => { if (!stopped && !busy) listen(); }, 300);
    else setState('idle');
  };
  setState('listening');
  try { rec.start(); } catch (err) { rec = null; setState('idle'); showError('聞き取りを始められませんでした。マイクを押してね'); }
}

// ---- 1往復 ----
let busy = false, stopped = false;
async function turn(text) {
  busy = true; stopped = false;
  addBubble('user', text);
  setState('thinking');
  const el = addBubble('model', '');
  const chunker = makeChunker((s) => speaker.add(s));
  try {
    const full = await askGemini(text, (t) => { el.textContent += t; chunker.push(t); $('log').scrollTop = $('log').scrollHeight; });
    chunker.end();
    history.push({ role: 'user', text }, { role: 'model', text: full });
    await speaker.idle();
  } catch (err) {
    if (err.name !== 'AbortError') { el.remove(); showError(err.message); }
  } finally {
    busy = false; controller = null;
  }
  if (settings.handsfree && !stopped) listen(); else setState('idle');
}

function stopAll() {
  stopped = true;
  if (rec) rec.abort();
  if (controller) controller.abort();
  speaker.cancel();
  setState('idle');
}

// ---- 画面 ----
const STATUS = { idle: 'マイクを押して話しかけてね', listening: '聞いてるよ…', thinking: '考え中…', speaking: 'しゃべってるよ' };
function setState(s) { document.body.dataset.state = s; $('status').textContent = STATUS[s] || ''; }
function showError(m) { addBubble('error', m); }

// 続けて聞くあいだは画面を消さない（消えると Safari が止まる）。
let wakeLock = null;
async function keepAwake(on) {
  try {
    if (on && !wakeLock && navigator.wakeLock) { wakeLock = await navigator.wakeLock.request('screen'); wakeLock.onrelease = () => { wakeLock = null; }; }
    if (!on && wakeLock) { await wakeLock.release(); wakeLock = null; }
  } catch {}
}
document.addEventListener('visibilitychange', () => { if (document.visibilityState === 'visible' && settings.handsfree) keepAwake(true); });

let unlocked = false;
function unlockAudio() { if (!unlocked) { unlocked = true; tts().unlock?.(); } }

$('mic').onclick = () => {
  unlockAudio();
  stopped = false;
  if (rec) { rec.stop(); return; }
  if (busy) { stopAll(); }
  listen();
};
$('stop').onclick = stopAll;
$('typeForm').onsubmit = (e) => {
  e.preventDefault();
  unlockAudio();
  const t = $('typeInput').value.trim();
  if (!t || busy) return;
  $('typeInput').value = '';
  turn(t);
};
$('handsfree').checked = settings.handsfree;
$('handsfree').onchange = (e) => { store.set('handsfree', e.target.checked ? '1' : '0'); keepAwake(e.target.checked); };

// 設定画面
function fillVoices() {
  const sel = $('voice');
  sel.innerHTML = '';
  sel.add(new Option('おまかせ', ''));
  for (const v of tts().voices()) sel.add(new Option(v.name, v.id, false, v.id === settings.voice));
}
function openSettings() {
  $('apiKey').value = settings.apiKey;
  fillModels([]);
  $('systemPrompt').value = settings.prompt;
  const eng = $('ttsEngine');
  eng.innerHTML = '';
  for (const [id, e] of Object.entries(TTS_ENGINES)) eng.add(new Option(e.label, id, false, id === settings.engine));
  fillVoices();
  $('rate').value = settings.rate;
  $('rateOut').textContent = settings.rate.toFixed(2);
  $('settings').showModal();
}
$('openSettings').onclick = openSettings;
$('apiKey').onchange = (e) => { store.set('apiKey', e.target.value.trim()); if (settings.apiKey) loadModels().catch(() => {}); };
$('model').onchange = (e) => store.set('model', e.target.value);
$('loadModels').onclick = () => loadModels().catch((e) => alert(e.message));
$('systemPrompt').onchange = (e) => store.set('prompt', e.target.value);
$('resetPrompt').onclick = () => { localStorage.removeItem('gt.prompt'); $('systemPrompt').value = DEFAULT_PROMPT; };
$('ttsEngine').onchange = (e) => { store.set('engine', e.target.value); fillVoices(); };
$('voice').onchange = (e) => store.set('voice', e.target.value);
$('rate').oninput = (e) => { store.set('rate', e.target.value); $('rateOut').textContent = Number(e.target.value).toFixed(2); };
$('clearLog').onclick = () => { history = []; $('log').innerHTML = ''; };
if ('speechSynthesis' in window) speechSynthesis.onvoiceschanged = () => { if ($('settings').open) fillVoices(); };

setState('idle');
if (!settings.apiKey) addBubble('error', '右上の ⚙︎ から Gemini API キーを入れてね');
if (settings.handsfree) keepAwake(true);
