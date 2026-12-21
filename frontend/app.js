/* Neural Brain - chat and voice screen.
   No framework, no build step, nothing loaded from other sites.
   Model output is always placed with textContent, never as HTML. */
(function () {
  'use strict';

  var $ = function (id) { return document.getElementById(id); };
  var REDUCED = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  // ───────────────────────── settings ─────────────────────────

  var DEFAULTS = { key: '', system: '', lang: '', voice: '', handsfree: false, speakChat: false, model: '' };
  var settings = Object.assign({}, DEFAULTS);
  try {
    Object.assign(settings, JSON.parse(localStorage.getItem('neural-brain.settings') || '{}'));
  } catch (e) { /* storage unavailable: settings last for this visit only */ }

  function saveSettings() {
    try { localStorage.setItem('neural-brain.settings', JSON.stringify(settings)); } catch (e) { /* same */ }
  }

  // ───────────────────────── gateway calls ─────────────────────────

  function headers(extra) {
    var h = Object.assign({}, extra || {});
    if (settings.key) h.Authorization = 'Bearer ' + settings.key;
    return h;
  }

  function explain(status, body) {
    var message = body && (body.detail || (body.error && body.error.message));
    if (status === 401 || status === 403) {
      return 'This gateway needs an access key. Open Settings and enter it.';
    }
    return (typeof message === 'string' && message) || ('The gateway answered with error ' + status + '.');
  }

  function getJSON(path) {
    return fetch(path, { headers: headers() }).then(function (r) {
      return r.json().catch(function () { return {}; }).then(function (body) {
        if (!r.ok) { var e = new Error(explain(r.status, body)); e.status = r.status; throw e; }
        return body;
      });
    });
  }

  // Read a server-sent-event stream, calling onEvent with each JSON payload.
  function readEvents(response, onEvent) {
    var reader = response.body.getReader();
    var decoder = new TextDecoder();
    var buffer = '';
    function pump() {
      return reader.read().then(function (step) {
        if (step.done) return;
        buffer += decoder.decode(step.value, { stream: true });
        var lines = buffer.split('\n');
        buffer = lines.pop();
        lines.forEach(function (line) {
          line = line.trim();
          if (line.indexOf('data:') !== 0) return;
          var payload = line.slice(5).trim();
          if (!payload || payload === '[DONE]') return;
          try { onEvent(JSON.parse(payload)); } catch (e) { /* ignore a malformed line */ }
        });
        return pump();
      });
    }
    return pump();
  }

  // ───────────────────────── kolam ─────────────────────────
  // Dots first, then a loop carried round each one; neighbouring loops interlock.

  var DOTS = (function () {
    var rows = [1, 3, 5, 3, 1], out = [];
    rows.forEach(function (count, row) {
      for (var i = 0; i < count; i++) out.push({ x: i - (count - 1) / 2, y: row - 2 });
    });
    return out;
  })();

  function cssVar(name) { return getComputedStyle(document.documentElement).getPropertyValue(name).trim(); }
  var INK = { rice: cssVar('--rice'), dim: cssVar('--rice-dim'), turmeric: cssVar('--turmeric'), kumkum: cssVar('--kumkum') };

  // state: 'still' | 'listening' | 'hearing' | 'thinking' | 'speaking'
  function drawKolam(canvas, state, level, t) {
    var ctx = canvas.getContext('2d');
    var size = canvas.width, c = size / 2, gap = size / 6.4;
    var base = gap * 0.62;
    ctx.clearRect(0, 0, size, size);
    ctx.lineCap = 'round';
    ctx.lineWidth = Math.max(1.2, size / 190) * (1 + level * 1.4);
    ctx.strokeStyle = state === 'hearing' ? INK.turmeric : INK.rice;
    ctx.globalAlpha = state === 'still' || state === 'listening' ? 0.82 : 1;

    DOTS.forEach(function (dot, i) {
      var x = c + dot.x * gap, y = c + dot.y * gap;
      var ring = Math.abs(dot.x) + Math.abs(dot.y);            // distance from the centre dot
      var swell = 1;
      if (state === 'hearing' || state === 'speaking') {
        swell = 1 + level * 0.34 * (0.55 + 0.45 * Math.sin(t * 6 - ring * 1.3));
      } else if (state === 'listening') {
        swell = 1 + 0.035 * Math.sin(t * 1.6 - ring * 0.9);
      }
      ctx.beginPath();
      if (state === 'thinking') {
        // the line is being carried round: an arc travels each loop, outward from the centre
        var head = t * 3.2 - ring * 0.9 + (i % 2) * Math.PI;
        ctx.arc(x, y, base, head, head + Math.PI * 1.25);
      } else {
        ctx.arc(x, y, base * swell, 0, Math.PI * 2);
      }
      ctx.stroke();
    });

    ctx.globalAlpha = 1;
    DOTS.forEach(function (dot) {
      var centre = dot.x === 0 && dot.y === 0;
      ctx.beginPath();
      ctx.fillStyle = centre ? (state === 'hearing' ? INK.kumkum : INK.turmeric) : INK.rice;
      ctx.arc(c + dot.x * gap, c + dot.y * gap, size / (centre ? 62 : 110), 0, Math.PI * 2);
      ctx.fill();
    });
  }

  // ───────────────────────── safe rendering of model text ─────────────────────────

  function inline(parent, text) {
    // `code` and **bold** only; everything else is literal text.
    var pattern = /(`[^`\n]+`|\*\*[^*\n]+\*\*)/g, last = 0, m;
    while ((m = pattern.exec(text))) {
      if (m.index > last) parent.appendChild(document.createTextNode(text.slice(last, m.index)));
      var el = document.createElement(m[0][0] === '`' ? 'code' : 'strong');
      el.textContent = m[0][0] === '`' ? m[0].slice(1, -1) : m[0].slice(2, -2);
      parent.appendChild(el);
      last = m.index + m[0].length;
    }
    if (last < text.length) parent.appendChild(document.createTextNode(text.slice(last)));
  }

  function renderText(container, text) {
    container.textContent = '';
    var parts = text.split(/```/);
    parts.forEach(function (part, index) {
      if (index % 2 === 1) {                                   // inside a code fence
        var pre = document.createElement('pre'), code = document.createElement('code');
        code.textContent = part.replace(/^[a-zA-Z0-9_+-]*\n/, '').replace(/\n$/, '');
        pre.appendChild(code);
        container.appendChild(pre);
        return;
      }
      var list = null;
      part.split('\n').forEach(function (line) {
        var bullet = /^\s*(?:[-*•]|\d+[.)])\s+(.*)$/.exec(line);
        var heading = /^\s*#{1,6}\s+(.*)$/.exec(line);
        if (bullet) {
          var ordered = /^\s*\d/.test(line);
          if (!list || (list.tagName === 'OL') !== ordered) {
            list = document.createElement(ordered ? 'ol' : 'ul');
            container.appendChild(list);
          }
          var li = document.createElement('li');
          inline(li, bullet[1]);
          list.appendChild(li);
          return;
        }
        list = null;
        if (!line.trim()) return;
        var el = document.createElement(heading ? 'h3' : 'p');
        inline(el, heading ? heading[1] : line);
        container.appendChild(el);
      });
    });
    if (!container.firstChild) container.appendChild(document.createElement('p'));
  }

  // What a voice should say: no code, no markup.
  function speakable(text) {
    return text.replace(/```[\s\S]*?(```|$)/g, ' The code is on screen. ')
      .replace(/^\s*(?:[-*\u2022]|\d+[.)])\s+/gm, '')              // list markers are not words
      .replace(/[`*_#>]+/g, '').replace(/\[([^\]]+)\]\([^)]+\)/g, '$1').replace(/\s+/g, ' ').trim();
  }

  // ───────────────────────── chat ─────────────────────────

  var thread = $('thread'), input = $('composer-input');
  var history = [];             // [{role, content}] - kept in memory only, gone on reload
  var active = null;            // { controller } while an answer is streaming
  var models = [];

  function scrollDown() { thread.scrollTop = thread.scrollHeight; }

  function addUserTurn(text) {
    $('empty').hidden = true;
    var el = document.createElement('div');
    el.className = 'turn-user';
    el.textContent = text;
    thread.appendChild(el);
    scrollDown();
  }

  function addAnswerTurn() {
    var el = document.createElement('div');
    el.className = 'turn-answer writing';
    el.appendChild(document.createElement('p'));
    thread.appendChild(el);
    scrollDown();
    return el;
  }

  function shortModel(id) { return (id || '').replace(/^ollama\//, ''); }

  function addReceipt(info) {
    var row = document.createElement('div');
    row.className = 'receipt';
    function item(text, cls) {
      var s = document.createElement('span');
      s.textContent = text;
      if (cls) s.className = cls;
      row.appendChild(s);
    }
    var local = /^(ollama|lm_studio|vllm)$/.test(info.provider || '') ||
                models.some(function (m) { return m.id === info.model && m.is_local; });
    item(shortModel(info.model), local ? 'where-local' : '');
    item(local ? 'on this machine' : 'cloud');
    var tokens = info.usage && info.usage.total_tokens;
    if (tokens) item(tokens.toLocaleString() + ' tokens');
    if (info.cost_usd > 0) item('$' + info.cost_usd.toFixed(info.cost_usd < 0.01 ? 4 : 2));
    if (info.latency_ms) item((info.latency_ms / 1000).toFixed(1) + ' s');

    if (info.request_id) {
      [['Good answer', true], ['Poor answer', false]].forEach(function (pair) {
        var b = document.createElement('button');
        b.type = 'button';
        b.textContent = pair[0];
        b.setAttribute('aria-pressed', 'false');
        b.addEventListener('click', function () {
          fetch('/api/v1/learning/feedback', {
            method: 'POST', headers: headers({ 'Content-Type': 'application/json' }),
            body: JSON.stringify({ request_id: info.request_id, positive: pair[1] })
          }).then(function (r) {
            if (!r.ok) return;
            Array.prototype.forEach.call(row.querySelectorAll('button'), function (x) {
              x.disabled = true;
            });
            b.setAttribute('aria-pressed', 'true');
            b.textContent = pair[1] ? 'Marked good' : 'Marked poor';
          });
        });
        row.appendChild(b);
      });
    }
    thread.appendChild(row);
    scrollDown();
  }

  /* Ask the gateway. opts: { spoken, onText(fullText, delta), onDone(info), onError(message) } */
  function ask(text, opts) {
    opts = opts || {};
    history.push({ role: 'user', content: text });
    addUserTurn(text);
    var answer = addAnswerTurn();
    var full = '', info = {}, scheduled = false;
    var controller = new AbortController();
    active = { controller: controller };
    $('send').hidden = true; $('stop').hidden = false;

    var system = settings.system || '';
    if (opts.spoken) {
      system = (system ? system + '\n\n' : '') +
        'This is a spoken conversation. Answer in a few short, plain sentences, with no lists, ' +
        'headings, markup or code. Answer in the language the person speaks.';
    }

    function paint() {
      scheduled = false;
      renderText(answer, full);
      scrollDown();
    }

    function finish(failedMessage) {
      active = null;
      $('send').hidden = false; $('stop').hidden = true;
      answer.classList.remove('writing');
      if (failedMessage && !full) {
        answer.classList.add('failed');
        answer.textContent = failedMessage;
        history.pop();                                         // the question got no answer
      } else {
        renderText(answer, full || '(no answer)');
        history.push({ role: 'assistant', content: full });
        if (failedMessage) {
          var note = document.createElement('p');
          note.className = 'detail problem';
          note.textContent = 'The answer stopped early: ' + failedMessage;
          thread.appendChild(note);
        }
        if (info.model) addReceipt(info);
      }
      scrollDown();
    }

    fetch('/api/v1/chat/completions', {
      method: 'POST', signal: controller.signal,
      headers: headers({ 'Content-Type': 'application/json' }),
      body: JSON.stringify({
        model: settings.model || '', messages: history.slice(), system: system, stream: true,
        max_tokens: opts.spoken ? 700 : 4096,
        think: opts.spoken ? false : undefined      // a spoken reply should start at once
      })
    }).then(function (response) {
      if (!response.ok || !response.body) {
        return response.json().catch(function () { return {}; }).then(function (body) {
          throw new Error(explain(response.status, body));
        });
      }
      var failure = '';
      return readEvents(response, function (event) {
        if (event.error) { failure = event.error.message || 'The model stopped.'; return; }
        if (event.model) info.model = event.model;
        var choice = event.choices && event.choices[0];
        var delta = choice && choice.delta && choice.delta.content;
        if (delta) {
          full += delta;
          if (opts.onText) opts.onText(full, delta);
          if (!scheduled) { scheduled = true; requestAnimationFrame(paint); }
        }
        if (event.usage) {
          info.usage = event.usage; info.cost_usd = event.cost_usd; info.latency_ms = event.latency_ms;
          info.request_id = event.request_id; info.provider = event.provider;
        }
      }).then(function () {
        finish(failure);
        if (failure && !full) { if (opts.onError) opts.onError(failure); }
        else if (opts.onDone) opts.onDone(full, info);
      });
    }).catch(function (err) {
      var stopped = err && err.name === 'AbortError';
      finish(stopped ? (full ? '' : 'Stopped.') : (err.message || 'Could not reach the gateway.'));
      if (stopped) { if (opts.onDone) opts.onDone(full, info, true); }
      else if (opts.onError) opts.onError(err.message || 'Could not reach the gateway.');
      if (/access key/.test(err && err.message || '')) openSettings();
    });
  }

  function stopAnswer() { if (active) active.controller.abort(); }

  $('composer').addEventListener('submit', function (e) {
    e.preventDefault();
    var text = input.value.trim();
    if (!text || active) return;
    input.value = '';
    growInput();
    var speaker = settings.speakChat ? makeSpeaker() : null;
    ask(text, {
      onText: speaker ? function (all) { speaker.feed(all, false); } : null,
      onDone: speaker ? function (all) { speaker.feed(all, true); } : null
    });
  });
  $('stop').addEventListener('click', function () { stopAnswer(); stopSpeaking(); });

  function growInput() {
    input.style.height = 'auto';
    input.style.height = Math.min(input.scrollHeight, 190) + 'px';
  }
  input.addEventListener('input', growInput);
  input.addEventListener('keydown', function (e) {
    if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) { e.preventDefault(); $('composer').requestSubmit(); }
  });

  $('new-chat').addEventListener('click', function () {
    stopAnswer(); stopSpeaking();
    history = [];
    Array.prototype.slice.call(thread.children).forEach(function (el) { if (el.id !== 'empty') el.remove(); });
    $('empty').hidden = false;
    $('voice-heard').textContent = ''; $('voice-reply').textContent = '';
    input.focus();
  });

  // ───────────────────────── models ─────────────────────────

  function loadModels() {
    var select = $('model');
    return getJSON('/api/models?available_only=true').then(function (list) {
      models = list.filter(function (m) { return m.category !== 'embedding'; });
      select.textContent = '';
      function group(label, items) {
        if (!items.length) return;
        var g = document.createElement('optgroup');
        g.label = label;
        items.forEach(function (m) {
          var o = document.createElement('option');
          o.value = m.value !== undefined ? m.value : m.id;
          o.textContent = m.label || shortModel(m.id);
          g.appendChild(o);
        });
        select.appendChild(g);
      }
      group('Let Neural Brain choose', [
        { value: '', label: 'Automatic, this machine first' },
        { value: 'ensemble/smart', label: 'Specialist for each question' }
      ]);
      group('On this machine', models.filter(function (m) { return m.is_local; }));
      var cloud = {};
      models.filter(function (m) { return !m.is_local; }).forEach(function (m) {
        (cloud[m.provider] = cloud[m.provider] || []).push(m);
      });
      Object.keys(cloud).sort().forEach(function (provider) {
        group(provider.charAt(0).toUpperCase() + provider.slice(1).replace('_', ' '), cloud[provider]);
      });
      var known = Array.prototype.some.call(select.options, function (o) { return o.value === settings.model; });
      select.value = known ? settings.model : '';
      settings.model = select.value;

      var local = models.filter(function (m) { return m.is_local; }).length;
      var detail = $('empty-detail');
      detail.className = 'detail';
      if (!models.length) {
        detail.className = 'detail problem';
        detail.textContent = 'No model can be reached yet. Start Ollama on this machine, or add a provider key ' +
          'such as OPENAI_API_KEY or GROQ_API_KEY to the gateway\u2019s .env file and restart it.';
      } else {
        detail.textContent = local + (local === 1 ? ' model' : ' models') + ' on this machine and ' +
          (models.length - local) + ' in the cloud are ready. Answers show which one replied and what it cost.';
      }
    }).catch(function (err) {
      select.textContent = '';
      var o = document.createElement('option');
      o.value = ''; o.textContent = 'Automatic, this machine first';
      select.appendChild(o);
      var detail = $('empty-detail');
      detail.className = 'detail problem';
      detail.textContent = err.message;
      if (err.status === 401 || err.status === 403) openSettings();
    });
  }
  $('model').addEventListener('change', function () { settings.model = $('model').value; saveSettings(); });

  // ───────────────────────── speaking (text to speech) ─────────────────────────

  var caps = { stt: [], tts: [] };
  var player = $('player');
  var speech = { queue: [], playing: false, level: 0, generation: 0, analyser: null, ctx: null };

  function audioContext() {
    if (!speech.ctx) {
      var Ctx = window.AudioContext || window.webkitAudioContext;
      if (!Ctx) return null;
      speech.ctx = new Ctx();
    }
    if (speech.ctx.state === 'suspended') speech.ctx.resume();
    return speech.ctx;
  }

  function wirePlayer() {
    var ctx = audioContext();
    if (!ctx || speech.analyser) return;
    try {
      var source = ctx.createMediaElementSource(player);
      speech.analyser = ctx.createAnalyser();
      speech.analyser.fftSize = 512;
      source.connect(speech.analyser);
      speech.analyser.connect(ctx.destination);
    } catch (e) { speech.analyser = null; }
  }

  function levelOf(analyser, buffer) {
    analyser.getByteTimeDomainData(buffer);
    var sum = 0;
    for (var i = 0; i < buffer.length; i++) { var v = (buffer[i] - 128) / 128; sum += v * v; }
    return Math.sqrt(sum / buffer.length);
  }

  function looksTamil(text) { return /[\u0B80-\u0BFF]/.test(text); }

  function fetchSpeech(text) {
    return fetch('/api/v1/audio/speech', {
      method: 'POST', headers: headers({ 'Content-Type': 'application/json' }),
      body: JSON.stringify({ input: text, voice: settings.voice || '', language: settings.lang || '', response_format: 'mp3' })
    }).then(function (r) {
      if (!r.ok) throw new Error('speech ' + r.status);
      return r.blob();
    });
  }

  function playNext() {
    if (speech.playing) return;
    var item = speech.queue.shift();
    if (!item) { if (voice.on) voiceSpokenOut(); return; }
    speech.playing = true;
    var generation = speech.generation;
    function done() {
      speech.playing = false;
      if (generation === speech.generation) playNext();
    }
    if (item.browser) {
      var u = new SpeechSynthesisUtterance(item.text);
      u.lang = settings.lang ? settings.lang : (looksTamil(item.text) ? 'ta-IN' : '');
      u.onend = done; u.onerror = done;
      window.speechSynthesis.speak(u);
      return;
    }
    item.audio.then(function (blob) {
      if (generation !== speech.generation) return;
      var url = URL.createObjectURL(blob);
      player.src = url;
      player.onended = player.onerror = function () { URL.revokeObjectURL(url); done(); };
      return player.play();
    }).catch(done);
  }

  function say(text) {
    text = speakable(text);
    if (!text) return;
    if (caps.tts.length) {
      wirePlayer();
      speech.queue.push({ text: text, audio: fetchSpeech(text) });   // fetch now, play in order
    } else if (window.speechSynthesis) {
      speech.queue.push({ text: text, browser: true });
    } else {
      return;
    }
    playNext();
  }

  function stopSpeaking() {
    speech.generation++;
    speech.queue = [];
    speech.playing = false;
    try { player.pause(); player.removeAttribute('src'); } catch (e) { /* nothing playing */ }
    if (window.speechSynthesis) window.speechSynthesis.cancel();
  }

  // Turns a growing answer into sentences and speaks each as soon as it is complete,
  // so the voice starts while the model is still writing.
  function makeSpeaker() {
    var spoken = 0;
    return {
      feed: function (all, finished) {
        var rest = all.slice(spoken);
        if ((rest.match(/```/g) || []).length % 2 === 1 && !finished) return;   // wait for the code block to close
        var pattern = /[\s\S]*?(?:[.!?\u0964](?=\s|$)|\n\n|\n(?=\s*[-*\d]))/g, m, cut = 0;
        while ((m = pattern.exec(rest))) {
          if (m[0].trim().length < 12 && !finished) continue;             // too short to be worth a request
          say(rest.slice(cut, pattern.lastIndex));
          cut = pattern.lastIndex;
        }
        if (finished && rest.slice(cut).trim()) { say(rest.slice(cut)); cut = rest.length; }
        spoken += cut;
      }
    };
  }

  // ───────────────────────── voice mode ─────────────────────────

  var voice = {
    on: false, state: 'still', stream: null, analyser: null, buffer: null, recorder: null, chunks: [],
    startedAt: 0, loudSince: 0, quietSince: 0, heardSpeech: false, floor: 0.012, recognition: null
  };
  var voiceCanvas = $('voice-kolam');

  var LABEL = {
    still: 'Tap the kolam and speak', listening: 'Listening', hearing: 'Listening',
    transcribing: 'Working out what you said', thinking: 'Thinking', speaking: 'Speaking'
  };

  function setVoiceState(state) {
    voice.state = state;
    $('voice-state').textContent = LABEL[state];
    $('kolam-button').setAttribute('aria-label',
      state === 'still' ? 'Start talking' :
      state === 'speaking' || state === 'thinking' ? 'Interrupt and talk' : 'Finish talking');
  }

  function voiceNote(text, problem) {
    var el = $('voice-note');
    el.textContent = text || '';
    el.className = problem ? 'detail problem' : 'detail';
  }

  function serverHears() { return caps.stt.length > 0; }
  function Recognition() { return window.SpeechRecognition || window.webkitSpeechRecognition; }

  function openMicrophone() {
    if (voice.stream) return Promise.resolve();
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      return Promise.reject(new Error('This browser will not share the microphone here. Open Neural Brain on ' +
        'localhost or over https.'));
    }
    return navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true }
    }).then(function (stream) {
      voice.stream = stream;
      var ctx = audioContext();
      if (ctx) {
        voice.analyser = ctx.createAnalyser();
        voice.analyser.fftSize = 1024;
        voice.buffer = new Uint8Array(voice.analyser.fftSize);
        ctx.createMediaStreamSource(stream).connect(voice.analyser);
      }
    }, function () {
      throw new Error('The microphone is blocked. Allow it for this page in the browser\u2019s site settings.');
    });
  }

  function startRecorder() {
    voice.chunks = [];
    var type = ['audio/webm;codecs=opus', 'audio/webm', 'audio/mp4'].filter(function (t) {
      return window.MediaRecorder && MediaRecorder.isTypeSupported(t);
    })[0];
    voice.recorder = new MediaRecorder(voice.stream, type ? { mimeType: type } : undefined);
    voice.recorder.ondataavailable = function (e) { if (e.data.size) voice.chunks.push(e.data); };
    voice.recorder.start(250);
    voice.startedAt = performance.now();
    voice.heardSpeech = false; voice.loudSince = 0; voice.quietSince = 0;
  }

  function dropRecorder() {
    var r = voice.recorder;
    voice.recorder = null;
    if (r && r.state !== 'inactive') { r.ondataavailable = null; r.onstop = null; try { r.stop(); } catch (e) { /* already stopped */ } }
  }

  function listen() {
    stopSpeaking();
    $('voice-heard').textContent = '';
    voiceNote('');
    if (serverHears()) {
      startRecorder();
      setVoiceState('listening');
    } else if (Recognition()) {
      listenWithBrowser();
    } else {
      setVoiceState('still');
      voiceNote('Nothing here can turn speech into text yet. Add GROQ_API_KEY, OPENAI_API_KEY or ' +
        'SARVAM_API_KEY to the gateway, or point NEURAL_BRAIN_STT_URL at a local speech server.', true);
    }
  }

  function listenWithBrowser() {
    var R = Recognition(), rec = new R();
    voice.recognition = rec;
    rec.lang = settings.lang === 'ta' ? 'ta-IN' : settings.lang === 'en' ? 'en-IN' : (settings.lang || navigator.language);
    rec.interimResults = true;
    var finalText = '';
    rec.onresult = function (e) {
      var text = '';
      for (var i = 0; i < e.results.length; i++) text += e.results[i][0].transcript;
      $('voice-heard').textContent = text;
      if (e.results[e.results.length - 1].isFinal) finalText = text;
      setVoiceState('hearing');
    };
    rec.onerror = function () { /* onend follows */ };
    rec.onend = function () {
      voice.recognition = null;
      if (!voice.on) return;
      if (finalText.trim()) answerSpoken(finalText.trim());
      else setVoiceState('still');
    };
    setVoiceState('listening');
    voiceNote('Using this browser\u2019s own speech recognition, which may send audio to the browser maker.');
    rec.start();
  }

  function finishUtterance() {
    var recorder = voice.recorder;
    if (!recorder) return;
    voice.recorder = null;
    setVoiceState('transcribing');
    recorder.onstop = function () {
      var blob = new Blob(voice.chunks, { type: recorder.mimeType || 'audio/webm' });
      var form = new FormData();
      form.append('file', blob, /mp4/.test(blob.type) ? 'speech.mp4' : 'speech.webm');
      if (settings.lang) form.append('language', settings.lang);
      fetch('/api/v1/audio/transcriptions', { method: 'POST', headers: headers(), body: form })
        .then(function (r) {
          return r.json().catch(function () { return {}; }).then(function (body) {
            if (!r.ok) throw new Error(explain(r.status, body));
            return body;
          });
        })
        .then(function (result) {
          if (!voice.on) return;
          var text = (result.text || '').trim();
          if (!text) {
            voiceNote('I did not catch any words. Try again a little closer to the microphone.');
            return settings.handsfree ? listen() : setVoiceState('still');
          }
          answerSpoken(text);
        })
        .catch(function (err) {
          if (!voice.on) return;
          setVoiceState('still');
          voiceNote(err.message, true);
        });
    };
    try { recorder.stop(); } catch (e) { setVoiceState('still'); }
  }

  function answerSpoken(text) {
    $('voice-heard').textContent = text;
    $('voice-reply').textContent = '';
    setVoiceState('thinking');
    var speaker = makeSpeaker();
    ask(text, {
      spoken: true,
      onText: function (all) {
        $('voice-reply').textContent = speakable(all).slice(-320);
        if (voice.state === 'thinking') setVoiceState('speaking');
        speaker.feed(all, false);
      },
      onDone: function (all, info, stopped) {
        if (stopped) return;
        speaker.feed(all, true);
        if (!speech.playing && !speech.queue.length) voiceSpokenOut();
      },
      onError: function (message) {
        if (!voice.on) return;
        setVoiceState('still');
        voiceNote(message, true);
      }
    });
  }

  // Called when the last sentence has been spoken.
  function voiceSpokenOut() {
    if (!voice.on || active) return;                    // the model is still writing
    if (voice.state !== 'speaking' && voice.state !== 'thinking') return;
    if (settings.handsfree) listen(); else setVoiceState('still');
  }

  function interrupt() {
    stopAnswer();
    stopSpeaking();
    dropRecorder();
    if (voice.recognition) { try { voice.recognition.abort(); } catch (e) { /* not running */ } }
  }

  function tapKolam() {
    if (!voice.on) return startVoice();
    if (voice.state === 'still') return listen();
    if (voice.state === 'listening' || voice.state === 'hearing') {
      if (voice.recognition) { try { voice.recognition.stop(); } catch (e) { /* ending anyway */ } return; }
      return finishUtterance();                         // push-to-talk: second tap sends it
    }
    if (voice.state === 'thinking' || voice.state === 'speaking') { interrupt(); return listen(); }
  }

  function startVoice() {
    voiceNote('');
    return openMicrophone().then(function () {
      voice.on = true;
      listen();
    }).catch(function (err) {
      setVoiceState('still');
      voiceNote(err.message, true);
    });
  }

  function endVoice() {
    voice.on = false;
    interrupt();
    if (voice.stream) { voice.stream.getTracks().forEach(function (t) { t.stop(); }); voice.stream = null; voice.analyser = null; }
    setVoiceState('still');
  }

  // Watches the microphone: decides when you have finished, and lets you talk over the reply.
  function watchMicrophone(now) {
    if (!voice.on || !voice.analyser) return 0;
    var level = levelOf(voice.analyser, voice.buffer);
    var loud = level > Math.max(0.02, voice.floor * 3);

    if (voice.state === 'listening' || voice.state === 'hearing') {
      if (!voice.recorder) return level;
      if (loud) {
        voice.loudSince = voice.loudSince || now;
        voice.quietSince = 0;
        if (!voice.heardSpeech && now - voice.loudSince > 140) { voice.heardSpeech = true; setVoiceState('hearing'); }
      } else {
        voice.loudSince = 0;
        voice.quietSince = voice.quietSince || now;
        if (!voice.heardSpeech) voice.floor = voice.floor * 0.95 + level * 0.05;     // learn the room
        if (voice.heardSpeech && now - voice.quietSince > 950) finishUtterance();
        else if (!voice.heardSpeech && now - voice.startedAt > 9000) { dropRecorder(); startRecorder(); }
      }
      if (voice.heardSpeech && now - voice.startedAt > 28000) finishUtterance();     // keep clips short
    } else if (voice.state === 'speaking' && settings.handsfree) {
      // Talking over the reply. A higher bar, since the speakers leak into the microphone.
      if (level > Math.max(0.07, voice.floor * 7)) {
        voice.loudSince = voice.loudSince || now;
        if (now - voice.loudSince > 320) { interrupt(); listen(); }
      } else { voice.loudSince = 0; }
    }
    return level;
  }

  $('kolam-button').addEventListener('click', tapKolam);
  $('end-voice').addEventListener('click', endVoice);
  $('handsfree').addEventListener('change', function () { settings.handsfree = $('handsfree').checked; saveSettings(); });

  // ───────────────────────── animation loop ─────────────────────────

  var playBuffer = new Uint8Array(512), shown = 0;
  function frame(now) {
    var mic = watchMicrophone(now);
    if (!$('voice').hidden) {
      var target = 0;
      if (voice.state === 'hearing' || voice.state === 'listening') target = Math.min(1, mic * 9);
      else if (voice.state === 'speaking') {
        target = speech.analyser && speech.playing ? Math.min(1, levelOf(speech.analyser, playBuffer) * 7)
                                                   : 0.35 + 0.25 * Math.sin(now / 160);
      }
      shown += (target - shown) * 0.25;
      var drawn = voice.state === 'transcribing' ? 'thinking' : voice.state;
      drawKolam(voiceCanvas, REDUCED && drawn === 'thinking' ? 'still' : drawn, REDUCED ? 0 : shown, now / 1000);
    }
    requestAnimationFrame(frame);
  }

  // ───────────────────────── modes and settings ─────────────────────────

  function showMode(mode) {
    var chat = mode === 'chat';
    $('chat').hidden = !chat; $('voice').hidden = chat;
    $('tab-chat').setAttribute('aria-selected', String(chat));
    $('tab-voice').setAttribute('aria-selected', String(!chat));
    if (chat) { endVoice(); input.focus(); }
  }
  $('tab-chat').addEventListener('click', function () { showMode('chat'); });
  $('tab-voice').addEventListener('click', function () { showMode('voice'); });

  function describeVoices() {
    var hear = caps.stt.length ? caps.stt.map(function (b) { return b.label; }).join(', ')
      : (Recognition() ? 'this browser' : 'nothing yet');
    var talk = caps.tts.length ? caps.tts.map(function (b) { return b.label; }).join(', ')
      : (window.speechSynthesis ? 'this browser\u2019s built-in voice' : 'nothing yet');
    $('voice-hint').textContent = 'Listening uses ' + hear + '. Speaking uses ' + talk +
      '. Voice names depend on the service: for Sarvam try shreya or shubh, for OpenAI alloy or nova.';
  }

  function openSettings() {
    $('key').value = settings.key; $('system').value = settings.system;
    $('lang').value = settings.lang; $('voice-name').value = settings.voice;
    $('speak-chat').checked = settings.speakChat;
    describeVoices();
    if (!$('settings').open) $('settings').showModal();
  }
  $('open-settings').addEventListener('click', openSettings);
  $('settings').addEventListener('close', function () {
    if ($('settings').returnValue !== 'save') return;
    settings.key = $('key').value.trim(); settings.system = $('system').value.trim();
    settings.lang = $('lang').value; settings.voice = $('voice-name').value.trim();
    settings.speakChat = $('speak-chat').checked;
    saveSettings();
    start();
  });

  // ───────────────────────── start ─────────────────────────

  function start() {
    $('handsfree').checked = !!settings.handsfree;
    loadModels();
    getJSON('/api/v1/audio/capabilities').then(function (c) {
      caps = { stt: c.stt || [], tts: c.tts || [] };
    }).catch(function () { caps = { stt: [], tts: [] }; });
  }

  drawKolam($('mark-kolam'), 'still', 0, 0);
  drawKolam($('empty-kolam'), 'still', 0, 0);
  drawKolam(voiceCanvas, 'still', 0, 0);
  setVoiceState('still');
  start();
  requestAnimationFrame(frame);
})();
