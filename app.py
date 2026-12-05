"""本地网页界面：python app.py，然后浏览器打开 http://127.0.0.1:7860"""

import os
import shutil
from datetime import datetime

import gradio as gr

from voiceqc.analyzer import analyze
from voiceqc.report import (ISSUE_HEADERS, ISSUE_TYPES, _en, audio_data_uri, candidates, char_html,
                            default_choice, issue_rows, sop_text)

# 点击播放：页面级脚本，用事件委托处理
#   - 逐字结果里的字（.qc-ch，data-s / data-e 是起止时间）
#   - 问题明细表里的任意一行（读这一行「▶ 起–止」那一格）
PLAY_JS = """
<script>
// 麦克风打不开时，Gradio 只在控制台报错、界面上什么都不显示。
// 这里拦截 getUserMedia 的失败，在页面顶部明确提示原因和解决办法。
(function () {
  const HELP = {
    NotAllowedError: '浏览器拒绝了麦克风权限。<br>① 点地址栏左侧的 🔒 / ⓘ 图标 → 「麦克风」改为「允许」→ 刷新页面；' +
      '<br>② 若是在 Claude 应用内置的浏览器里打开的：它不允许使用麦克风，请用 Chrome / Edge 打开 <b>http://127.0.0.1:7860</b>；' +
      '<br>③ 仍不行：Windows「设置 → 隐私和安全性 → 麦克风」里打开「允许应用访问麦克风」和「允许桌面应用访问麦克风」。',
    NotReadableError: '麦克风被其它程序占用（如微信、腾讯会议、录音软件），关掉它们后再点「录制」。',
    NotFoundError: '没有找到麦克风设备，请检查麦克风是否插好、在 Windows 声音设置里是否被禁用。',
    OverconstrainedError: '选中的麦克风不可用，请在「录制」右边的下拉框换一个麦克风。'
  };
  function show(name, msg) {
    let b = document.getElementById('qc-mic-help');
    if (!b) {
      b = document.createElement('div');
      b.id = 'qc-mic-help';
      b.style.cssText = 'position:fixed;top:16px;left:50%;transform:translateX(-50%);z-index:9999;max-width:720px;' +
        'background:#fff7ed;border:1px solid #fb923c;color:#7c2d12;padding:14px 40px 14px 18px;border-radius:12px;' +
        'box-shadow:0 8px 30px rgba(0,0,0,.15);font-size:14px;line-height:1.7';
      document.body.appendChild(b);
    }
    b.innerHTML = '<b>🎙 麦克风打不开</b>（' + name + '）<br>' + (HELP[name] || msg) +
      '<span style="position:absolute;right:14px;top:10px;cursor:pointer;font-size:18px" ' +
      'onclick="this.parentNode.remove()">×</span>';
  }
  if (navigator.mediaDevices && navigator.mediaDevices.getUserMedia) {
    const orig = navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices);
    navigator.mediaDevices.getUserMedia = async function (c) {
      try {
        const s = await orig(c);
        const b = document.getElementById('qc-mic-help'); if (b) b.remove();
        return s;
      } catch (err) {
        if (c && c.audio) show(err.name || 'Error', err.message || String(err));
        throw err;
      }
    };
  } else {
    window.addEventListener('load', () => show('NoMediaDevices',
      '当前页面无法使用麦克风。请用 Chrome / Edge 打开 <b>http://127.0.0.1:7860</b>（不要用局域网 IP 地址打开）。'));
  }
})();
(function () {
  let timer = null;
  function clearMarks() {
    document.querySelectorAll('.qc-playing').forEach(x => x.classList.remove('qc-playing'));
  }
  function stop(a) {
    a.pause();
    if (timer) { clearInterval(timer); timer = null; }
    clearMarks();
  }
  // 右下角的小提示：确认点击被收到了；播放失败时显示具体原因（不再无声失败）
  let toastTimer = null;
  function toast(msg, bad) {
    let el = document.getElementById('qc-toast');
    if (!el) {
      el = document.createElement('div'); el.id = 'qc-toast';
      el.style.cssText = 'position:fixed;right:20px;bottom:20px;z-index:9999;padding:10px 16px;border-radius:10px;' +
        'font-size:14px;box-shadow:0 6px 20px rgba(0,0,0,.15);transition:opacity .2s';
      document.body.appendChild(el);
    }
    el.textContent = msg;
    el.style.background = bad ? '#fef2f2' : '#eef2ff';
    el.style.color = bad ? '#991b1b' : '#3730a3';
    el.style.border = '1px solid ' + (bad ? '#fca5a5' : '#c7d2fe');
    el.style.opacity = '1';
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => { el.style.opacity = '0'; }, bad ? 8000 : 1500);
  }
  function play(s, e, mark, label) {
    const a = document.getElementById('qc-audio');
    if (!a) { toast('还没有可播放的音频：请先点「开始检测」', true); return; }
    if (isNaN(s) || isNaN(e)) return;
    stop(a);
    if (!a.dataset.qcBound) {
      a.dataset.qcBound = '1';
      a.addEventListener('error', () => toast('音频无法解码（错误码 ' + (a.error && a.error.code) + '），请重新检测一次', true));
    }
    const rateEl = document.querySelector('#qc-rate input:checked');
    const go = function () {
      a.playbackRate = rateEl ? parseFloat(rateEl.value) : 1.0;
      a.currentTime = s;
      if (mark) mark.classList.add('qc-playing');
      toast('▶ 正在播放 ' + (label || '') + '（' + s.toFixed(2) + '–' + e.toFixed(2) + ' 秒）');
      const p = a.play();
      if (p && p.catch) p.catch(err => { stop(a); toast('播放失败：' + err.name + '：' + err.message, true); });
      // timeupdate 事件约 250ms 才触发一次，会播过头；改成每 10ms 检查一次
      timer = setInterval(function () { if (a.currentTime >= e) stop(a); }, 10);
    };
    // 音频还没加载好时先等元数据，否则跳转位置会被浏览器忽略
    if (a.readyState >= 1) go(); else { a.addEventListener('loadedmetadata', go, { once: true }); a.load(); }
  }
  document.addEventListener('click', function (ev) {
    const t = ev.target;
    if (!t.closest) return;
    const ch = t.closest('.qc-ch');
    if (ch) { play(parseFloat(ch.dataset.s), parseFloat(ch.dataset.e), ch, '「' + ch.firstChild.textContent + '」'); return; }
    const tbl = t.closest('#qc-table');
    if (!tbl) return;
    if (t.matches('input, textarea') || t.closest('[role=columnheader], th')) return;  // 勾选/编辑/表头不播放
    const row = t.closest('tr, [role=row]');
    if (!row) return;
    const m = row.textContent.match(/▶\\s*([\\d.]+)\\s*[–-]\\s*([\\d.]+)/);
    if (m) play(parseFloat(m[1]), parseFloat(m[2]), row, '这一处');
  });
})();
</script>
<style>
.qc-ch.qc-playing{box-shadow:0 0 0 3px #2563eb inset}
.qc-ch:hover{filter:brightness(0.9)}
#qc-table .qc-playing td, #qc-table .qc-playing [role=gridcell]{background:#dbeafe !important}
</style>
<script>
// 自带录音器：不依赖 Gradio 的录音组件，直接用浏览器原生 MediaRecorder。
// 录完把文件塞进下面的音频框（等同于上传），后端会自动保存到 recordings/ 并给出下载按钮。
(function () {
  let rec = null, stream = null, chunks = [], t0 = 0, tick = null, actx = null, raf = null;
  const $ = id => document.getElementById(id);
  function fmt(s) { s = Math.floor(s); return String(Math.floor(s / 60)).padStart(2, '0') + ':' + String(s % 60).padStart(2, '0'); }
  function setUI(on) {
    const b = $('qc-rec-btn'); if (!b) return;
    b.classList.toggle('on', on);
    b.textContent = on ? '■ 停止录音' : '● 开始录音';
    $('qc-rec-hint').textContent = on ? '正在录音…再点一次停止' : '点击开始录音，再点一次停止；录完自动放进下面的音频框';
  }
  async function putIntoAudioBox(file) {
    const box = $('qc-audio-in'); if (!box) return;
    let input = box.querySelector('input[type=file]');
    if (!input) {   // 音频框里已有音频：先清除，再放新的
      const clr = [...box.querySelectorAll('button')].find(b =>
        /清除|Clear/i.test((b.getAttribute('aria-label') || '') + (b.title || '') + b.textContent));
      if (clr) clr.click();
      for (let i = 0; i < 40 && !(input = box.querySelector('input[type=file]')); i++)
        await new Promise(r => setTimeout(r, 50));
    }
    if (!input) { alert('录音完成，但没能放进音频框，请刷新页面后重试'); return; }
    const dt = new DataTransfer(); dt.items.add(file);
    input.files = dt.files;
    input.dispatchEvent(new Event('change', { bubbles: true }));
  }
  async function start() {
    // 关掉浏览器的降噪/回声消除/自动增益：质检要听原始声音，不能被浏览器"美化"
    stream = await navigator.mediaDevices.getUserMedia({ audio: {
      echoCancellation: false, noiseSuppression: false, autoGainControl: false } });
    const mime = ['audio/webm;codecs=opus', 'audio/webm', 'audio/ogg;codecs=opus'].find(m => MediaRecorder.isTypeSupported(m)) || '';
    rec = new MediaRecorder(stream, mime ? { mimeType: mime } : {});
    chunks = [];
    rec.ondataavailable = e => { if (e.data.size) chunks.push(e.data); };
    rec.onstop = async () => {
      stream.getTracks().forEach(t => t.stop());
      if (actx) { actx.close(); actx = null; } cancelAnimationFrame(raf);
      const lv = $('qc-rec-level'); if (lv) lv.style.width = '0%';
      const d = new Date(), p = n => String(n).padStart(2, '0');
      const name = '录音_' + d.getFullYear() + p(d.getMonth() + 1) + p(d.getDate()) + '_' + p(d.getHours()) + p(d.getMinutes()) + p(d.getSeconds()) + '.webm';
      await putIntoAudioBox(new File(chunks, name, { type: rec.mimeType || 'audio/webm' }));
    };
    rec.start(250);
    t0 = Date.now();
    tick = setInterval(() => { const t = $('qc-rec-time'); if (t) t.textContent = fmt((Date.now() - t0) / 1000); }, 200);
    // 音量条：确认麦克风真的有声音进来
    actx = new AudioContext();
    const an = actx.createAnalyser(); an.fftSize = 1024;
    actx.createMediaStreamSource(stream).connect(an);
    const buf = new Float32Array(an.fftSize);
    (function loop() {
      an.getFloatTimeDomainData(buf);
      let pk = 0; for (const v of buf) pk = Math.max(pk, Math.abs(v));
      const lv = $('qc-rec-level'); if (lv) lv.style.width = Math.min(100, pk * 140) + '%';
      raf = requestAnimationFrame(loop);
    })();
    setUI(true);
  }
  function stop() { clearInterval(tick); if (rec && rec.state !== 'inactive') rec.stop(); setUI(false); }
  document.addEventListener('click', async ev => {
    if (!ev.target.closest || !ev.target.closest('#qc-rec-btn')) return;
    if (rec && rec.state === 'recording') { stop(); return; }
    try { await start(); } catch (e) { setUI(false); }   // 失败原因由上面的麦克风提示显示
  });
})();
</script>
"""


RECORD_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "recordings")


def save_recording(path):
    """录音结束：存一份到 recordings/ 文件夹（带时间戳），并给出下载按钮。"""
    if not path:
        return gr.update(visible=False)
    os.makedirs(RECORD_DIR, exist_ok=True)
    name = "录音_" + datetime.now().strftime("%Y%m%d_%H%M%S") + ".wav"
    dst = os.path.join(RECORD_DIR, name)
    try:
        # 浏览器录的是 webm，转成通用的 wav 再保存（用 imageio-ffmpeg 自带的 ffmpeg）
        import subprocess
        import imageio_ffmpeg
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-y", "-i", path, dst],
                       check=True, capture_output=True)
    except Exception:
        name = name[:-4] + os.path.splitext(path)[1]
        dst = os.path.join(RECORD_DIR, name)
        shutil.copy(path, dst)
    return gr.update(value=dst, visible=True, label=f"⬇ 下载录音（已保存到 recordings/{name}）")


def _fresh(text, state):
    """换了新音频：清掉上一次的结果；原文框里如果是上次自动识别填进去的文字，也一起清掉
    （自己输入/粘贴的原文保留，方便同一段原文录多遍）。"""
    auto = (state or {}).get("auto_text")
    keep = text if not (auto and (text or "").strip() == auto.strip()) else ""
    # 结果清空，但保留"哪段原文是自动填的"这条记录：换音频时「清除旧音频」和「放入新音频」
    # 两个事件先后触发，第二个事件也要能认出并清掉它
    return keep, EMPTY, "", [], ({"auto_text": auto} if auto else None)


def on_audio_in(path, text, state):
    """音频框收到文件（录音或上传）：清掉旧结果；如果是自带录音器录的，保存并给出下载按钮。"""
    dl = save_recording(path) if path and os.path.basename(path).startswith("录音_")         else gr.update(visible=False)
    return (dl, *_fresh(text, state))


def on_audio_clear(text, state):
    return (gr.update(visible=False), *_fresh(text, state))


def reset_all():
    """「清除，重新开始」：音频、原文、结果、报告、明细全部清空。"""
    return None, gr.update(visible=False), "", EMPTY, "", [], None


RECORDER = """
<div id="qc-recorder">
  <button id="qc-rec-btn" type="button">● 开始录音</button>
  <div class="qc-rec-side">
    <div class="qc-rec-row"><span id="qc-rec-time">00:00</span>
      <div class="qc-meter"><div id="qc-rec-level"></div></div></div>
    <div id="qc-rec-hint">点击开始录音，再点一次停止；录完自动放进下面的音频框</div>
  </div>
</div>
<div class="qc-or">或上传音频文件 ↓</div>
"""


def run(lang, audio, text, use_asr, pron_sens, strictness, sib, noise):
    if not audio:
        raise gr.Error("还没有音频：请先点「开始录音」录一段（再点一次停止），或上传文件。"
                       "如果录音没反应，看页面顶部的麦克风提示。", duration=None)
    try:
        r = analyze(audio, (text or "").strip(), use_asr=use_asr, strictness=strictness,
                    lang="en" if lang == "English" else "zh",
                    pron_thresh={"warn_sev": pron_sens},
                    audio_thresh={"hf_floor": sib, "flat_floor": noise})
        uri = audio_data_uri(audio)
    except Exception as e:  # 把真实原因显示在界面上，而不是只显示「错误」
        import traceback
        traceback.print_exc()
        raise gr.Error(f"检测失败：{type(e).__name__}: {e}", duration=None)
    cands = candidates(r)
    chosen = default_choice(cands)
    new_text = r.script if r.auto_script else text   # 自动识别的原文填回原文框，可改正后再检测
    state = {"r": r, "cands": cands, "uri": uri,
             "auto_text": new_text if r.auto_script else None}   # 记住哪些原文是自动填的
    return (char_html(r, uri, chosen), sop_text(r, chosen), issue_rows(r, cands, chosen),
            new_text, state)


def _row_key(row) -> str:
    return f"{row[1]}|{row[2]}|{row[5]}"


def regen(table, state):
    """勾选/取消勾选、或修改英文表述后，重新生成报告。"""
    if not state or "r" not in state:
        return gr.update(), gr.update()
    r, cands = state["r"], state["cands"]
    rows = table.values.tolist() if hasattr(table, "values") else (table or [])
    # 用「播放时间段+时间+问题」对应回候选问题，表格被排序过也不会错位
    index = {_row_key(row): it for row, it in zip(issue_rows(r, cands, []), cands)}
    chosen, texts = [], {}
    for row in rows:
        it = index.get(_row_key(row))
        if it is None:
            continue
        if row[0] is True or str(row[0]).lower() in ("true", "1"):
            chosen.append(it)
            en = str(row[8] or "").strip()
            if en and en != _en(r, it):
                texts[id(it)] = en
    return char_html(r, state["uri"], chosen), sop_text(r, chosen, texts)


THEME = gr.themes.Soft(
    primary_hue="indigo", secondary_hue="slate", neutral_hue="slate", radius_size="lg",
    font=[gr.themes.Font("Microsoft YaHei UI"), gr.themes.Font("PingFang SC"), "system-ui", "sans-serif"],
).set(
    body_background_fill="#f5f6fb",
    block_border_width="0px",
    block_shadow="0 1px 2px rgba(15,23,42,.04), 0 4px 16px rgba(15,23,42,.06)",
    button_primary_background_fill="linear-gradient(90deg,#4f46e5,#6366f1)",
    button_primary_background_fill_hover="linear-gradient(90deg,#4338ca,#4f46e5)",
)

CSS = """
.gradio-container {max-width: 1320px !important; margin: 0 auto !important;}
footer {display: none !important;}
#qc-hero {background: linear-gradient(120deg,#312e81 0%,#4f46e5 55%,#7c3aed 100%);
  border-radius: 18px; padding: 26px 30px; color: #fff; margin-bottom: 6px;
  box-shadow: 0 10px 30px rgba(79,70,229,.25);}
#qc-hero, #qc-hero * {color: #ffffff !important;}
#qc-hero h1 {margin: 0 0 6px; font-size: 26px; font-weight: 700; letter-spacing: .5px;
  text-shadow: 0 1px 2px rgba(0,0,0,.25);}
#qc-hero p {margin: 0; font-size: 14.5px; line-height: 1.6; text-shadow: 0 1px 2px rgba(0,0,0,.2);}
#qc-hero .tags {margin-top: 14px; display: flex; gap: 8px; flex-wrap: wrap;}
#qc-hero .tags span {background: rgba(255,255,255,.22); border: 1px solid rgba(255,255,255,.4);
  padding: 3px 10px; border-radius: 999px; font-size: 12px;}
.qc-step {font-size: 15px; font-weight: 700; color: #1e1b4b; margin: 2px 0 -4px;
  display: flex; align-items: center; gap: 8px;}
.qc-step b {display: inline-flex; width: 22px; height: 22px; border-radius: 50%;
  background: #4f46e5; color: #fff; font-size: 12px; align-items: center; justify-content: center;}
.qc-panel {background: #fff; border-radius: 16px; padding: 18px !important;
  box-shadow: 0 1px 2px rgba(15,23,42,.04), 0 4px 16px rgba(15,23,42,.06);}
#qc-run {height: 52px; font-size: 17px; font-weight: 700; letter-spacing: 2px;}
#qc-report textarea {font-family: "Cascadia Mono", Consolas, "Microsoft YaHei UI", monospace;
  font-size: 13.5px; line-height: 1.65; background: #fafaff;}
#qc-chars {min-height: 120px;}
.qc-empty {color: #94a3b8; text-align: center; padding: 36px 0; font-size: 14px;}
#qc-recorder {display: flex; align-items: center; gap: 14px; padding: 14px; border-radius: 14px;
  background: linear-gradient(135deg,#eef2ff,#f5f3ff); border: 1px solid #e0e7ff;}
#qc-rec-btn {flex: none; border: none; cursor: pointer; border-radius: 999px; padding: 12px 22px;
  font-size: 16px; font-weight: 700; color: #fff; background: #ef4444;
  box-shadow: 0 4px 14px rgba(239,68,68,.35); transition: transform .1s;}
#qc-rec-btn:hover {transform: translateY(-1px);}
#qc-rec-btn.on {background: #111827; box-shadow: 0 0 0 0 rgba(239,68,68,.6); animation: qcpulse 1.4s infinite;}
@keyframes qcpulse {0% {box-shadow: 0 0 0 0 rgba(239,68,68,.55);} 100% {box-shadow: 0 0 0 14px rgba(239,68,68,0);}}
.qc-rec-side {flex: 1; min-width: 0;}
.qc-rec-row {display: flex; align-items: center; gap: 10px;}
#qc-rec-time {font-family: Consolas, monospace; font-size: 18px; font-weight: 700; color: #1e1b4b;}
.qc-meter {flex: 1; height: 8px; background: #e0e7ff; border-radius: 99px; overflow: hidden;}
#qc-rec-level {height: 100%; width: 0%; background: linear-gradient(90deg,#22c55e,#eab308,#ef4444);
  transition: width .06s linear;}
#qc-rec-hint {font-size: 12.5px; color: #64748b; margin-top: 6px;}
.qc-or {font-size: 12.5px; color: #94a3b8; margin: 10px 0 -6px 2px;}
"""

HERO = """
<div id="qc-hero">
  <h1>语音逐字质检 · 中文 / English</h1>
  <p>录音或上传一段 TTS / 克隆语音，逐字检查发音、音质与停顿，按 SOP 生成 Observed issues + Summary 报告。全部在本机运行。</p>
  <div class="tags"><span>🌐 纯中文 · 纯英文</span><span>🎙 直接录音</span><span>🔤 逐字发音 · 听起来像什么</span>
  <span>🔊 尖锐 / 沙哑 / 噪音 / 削波</span><span>⏸ 不自然停顿</span><span>▶ 点字即播</span></div>
</div>
"""

EMPTY = '<div class="qc-empty">检测结果会显示在这里 · 点击任意字可单独播放</div>'

with gr.Blocks(title="语音逐字质检") as demo:
    state = gr.State(None)
    gr.HTML(HERO)
    with gr.Row(equal_height=False):
        # ---------------- 左：输入 ----------------
        with gr.Column(scale=4, elem_classes="qc-panel"):
            lang = gr.Radio(["中文", "English"], value="中文", label="语言 / Language",
                            info="纯中文按字检查；纯英文按词检查", elem_id="qc-lang")
            gr.HTML('<div class="qc-step"><b>1</b>录音或上传音频</div>')
            gr.HTML(RECORDER)
            # 录音由上面的自带录音器完成（录完自动放进这个框），这里只保留上传；
            # 不让 Gradio 转格式（它要调用系统里的 ffmpeg/ffprobe，本机没有），由 analyzer 自己解码
            audio = gr.Audio(sources=["upload"], type="filepath", elem_id="qc-audio-in",
                             show_label=False, buttons=["download"],
                             waveform_options=gr.WaveformOptions(waveform_color="#c7d2fe",
                                                                 waveform_progress_color="#4f46e5"))
            rec_dl = gr.DownloadButton("⬇ 下载录音", visible=False, variant="secondary", size="sm")
            step2 = gr.HTML('<div class="qc-step"><b>2</b>原文（可选）</div>')
            text = gr.Textbox(lines=4, show_label=False,
                              placeholder="粘贴 TTS 的原文；留空则自动识别并填回这里，可改正后再检测一次")
            with gr.Accordion("⚙ 高级设置", open=False):
                use_asr = gr.Checkbox(True, label="有原文时，用识别模型交叉验证")
                pron_sens = gr.Slider(0.1, 0.6, 0.30, step=0.02,
                                      label="标色灵敏度（只影响上色，不影响报告）")
                strictness = gr.Slider(0, 1, 0.5, step=0.05, label="发音严格度（越大越严）")
                sib = gr.Slider(0.04, 0.4, 0.12, step=0.01, label="尖锐阈值（越小越敏感）")
                noise = gr.Slider(0.05, 0.5, 0.20, step=0.01, label="噪音阈值（越小越敏感）")
            btn = gr.Button("开始检测", variant="primary", elem_id="qc-run")
            reset = gr.Button("🔄 清除，重新开始", variant="secondary", size="sm")
            with gr.Accordion("📂 示例音频", open=False):
                _demo_text = "我们今天去银行办理业务，天气很好，大家都很开心。"
                gr.Examples(
                    examples=[["samples/correct.wav", _demo_text], ["samples/wrong_raw.wav", _demo_text],
                              ["samples/artifacts.wav", _demo_text]],
                    inputs=[audio, text], outputs=[lang], fn=lambda a, t: "中文",
                    run_on_click=True, cache_examples=False, label="中文：correct = 正确朗读；wrong_raw = 今天→明天、天气→天七；"
                                                "artifacts = 人为加了尖锐/噪声/削波")
                _en1 = "The quick brown fox jumps over the lazy dog near the river bank."
                _en2 = "I think the three girls went to the bank yesterday, and they bought very nice shoes."
                en_examples = gr.Examples(
                    examples=[["samples/en/correct_en.wav", _en1], ["samples/en/wrong_en.wav", _en1],
                              ["samples/en/correct2_en.wav", _en2], ["samples/en/wrong2_en.wav", _en2]],
                    inputs=[audio, text], outputs=[lang], fn=lambda a, t: "English",
                    run_on_click=True, cache_examples=False,
                    label="English：wrong_en = fox→box、river→liver；wrong2_en = three→free、bank→bang、"
                          "bought very→bow berry、shoes→shoe（选英文示例会自动切到 English）")
        # ---------------- 右：结果 ----------------
        with gr.Column(scale=7, elem_classes="qc-panel"):
            with gr.Row():
                gr.HTML('<div class="qc-step"><b>3</b>逐字 / 逐词结果</div>')
                rate = gr.Radio(["1.0", "0.75", "0.5"], value="1.0", show_label=False,
                                elem_id="qc-rate", info="播放速度", container=False)
            chars = gr.HTML(EMPTY, elem_id="qc-chars")
            gr.HTML('<div class="qc-step"><b>4</b>报告</div>')
            sop = gr.Textbox(lines=13, show_label=False, elem_id="qc-report", buttons=["copy"],
                             placeholder="Observed issues + Summary 会生成在这里，可一键复制")
    with gr.Column(elem_classes="qc-panel"):
        gr.HTML('<div class="qc-step"><b>5</b>问题明细 · 勾选要写进报告的条目（默认最显著的 3~6 条），'
                '点击任意一行播放该处，最后一列英文可直接修改</div>')
        table = gr.Dataframe(
            headers=ISSUE_HEADERS, datatype=ISSUE_TYPES, type="array", interactive=True,
            static_columns=[1, 2, 3, 4, 5, 6, 7], wrap=True, elem_id="qc-table", show_label=False,
            column_widths=["7%", "11%", "8%", "6%", "6%", "24%", "8%", "7%", "23%"])

    fresh_out = [text, chars, sop, table, state]
    audio.upload(on_audio_in, [audio, text, state], [rec_dl, *fresh_out])
    audio.clear(on_audio_clear, [text, state], [rec_dl, *fresh_out])
    reset.click(reset_all, None, [audio, rec_dl, *fresh_out])
    def on_lang(l):
        if l == "English":
            return (gr.update(value='<div class="qc-step"><b>2</b>原文（英文强烈建议填写）</div>'),
                    gr.update(placeholder="Paste the TTS script. 英文识别会照实转写读错的词，"
                                          "不填原文基本查不出读错，强烈建议填写"))
        return (gr.update(value='<div class="qc-step"><b>2</b>原文（可选）</div>'),
                gr.update(placeholder="粘贴 TTS 的原文；留空则自动识别并填回这里，可改正后再检测一次"))
    lang.change(on_lang, lang, [step2, text])
    btn.click(run, [lang, audio, text, use_asr, pron_sens, strictness, sib, noise],
              [chars, sop, table, text, state])
    table.input(regen, [table, state], [chars, sop])

if __name__ == "__main__":
    # 部署参数都走环境变量，本机直接运行时保持原来的默认值：
    #   QC_HOST       监听地址，默认 127.0.0.1（只允许本机访问）；服务器上配合 nginx 仍用 127.0.0.1
    #   QC_PORT       端口，默认 7860
    #   QC_USERS      登录账号，格式 "用户名:密码,用户名2:密码2"；不设则不需要登录（只建议本机使用）
    #   QC_ROOT_PATH  挂在网站子路径下时填，如 /voiceqc
    users = [u.split(":", 1) for u in os.environ.get("QC_USERS", "").split(",") if ":" in u]
    demo.queue(default_concurrency_limit=1, max_size=20)   # 模型吃 CPU，一次跑一个，其余排队
    demo.launch(server_name=os.environ.get("QC_HOST", "127.0.0.1"),
                server_port=int(os.environ.get("QC_PORT", "7860")),
                auth=[tuple(u) for u in users] or None,
                auth_message="请输入账号密码",
                root_path=os.environ.get("QC_ROOT_PATH", ""),
                head=PLAY_JS, theme=THEME, css=CSS)
