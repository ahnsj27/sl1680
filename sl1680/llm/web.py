#!/home/debian/nfs/llm/.venv/bin/python
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from llama_cpp import Llama

MODEL_PATH = "/home/debian/nfs/llm/models/qwen2.5-0.5b-instruct-q4_0.gguf"
HOST = os.environ.get("LLM_HOST", "0.0.0.0")
PORT = int(os.environ.get("LLM_PORT", "8080"))

print("Loading model...", flush=True)
llm = Llama(model_path=MODEL_PATH, n_ctx=2048, n_threads=4, verbose=False)
llm_lock = threading.Lock()
print("Model loaded.", flush=True)

HTML_PAGE = """<!doctype html>
<html lang="ko">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>sl1680 Local LLM (Qwen2.5-0.5B)</title>
<style>
  :root { color-scheme: light dark; --bg: #0f172a; --card: #1e293b; --text: #e2e8f0; --muted: #94a3b8; --user: #2563eb; --bot: #334155; --border: #334155; }
  @media (prefers-color-scheme: light) {
    :root { --bg: #f8fafc; --card: #ffffff; --text: #0f172a; --muted: #64748b; --user: #2563eb; --bot: #f1f5f9; --border: #e2e8f0; }
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--text); height: 100dvh; display: flex; flex-direction: column; }
  header { padding: 12px 16px; border-bottom: 1px solid var(--border); background: var(--card); display: flex; justify-content: space-between; align-items: center; }
  header h1 { margin: 0; font-size: 16px; font-weight: 600; }
  header span { font-size: 12px; color: var(--muted); }
  #chat { flex: 1; overflow-y: auto; padding: 16px; display: flex; flex-direction: column; gap: 12px; max-width: 820px; width: 100%; margin: 0 auto; }
  .msg { max-width: 85%; padding: 10px 14px; border-radius: 14px; line-height: 1.5; white-space: pre-wrap; word-break: break-word; font-size: 14px; }
  .user { align-self: flex-end; background: var(--user); color: #fff; border-bottom-right-radius: 4px; }
  .bot { align-self: flex-start; background: var(--bot); border-bottom-left-radius: 4px; }
  .meta { font-size: 11px; color: var(--muted); margin-top: 4px; }
  form { border-top: 1px solid var(--border); background: var(--card); padding: 12px 16px; }
  .bar { max-width: 820px; margin: 0 auto; display: flex; gap: 8px; }
  textarea { flex: 1; resize: none; padding: 10px 12px; border-radius: 10px; border: 1px solid var(--border); background: var(--bg); color: var(--text); font: inherit; font-size: 14px; min-height: 44px; max-height: 140px; }
  button { padding: 0 16px; border-radius: 10px; border: none; background: #2563eb; color: #fff; font-weight: 600; cursor: pointer; font-size: 14px; }
  button:disabled { opacity: 0.5; cursor: not-allowed; }
  .clear { background: transparent; color: var(--muted); border: 1px solid var(--border); padding: 6px 10px; font-size: 12px; }
</style>
</head>
<body>
<header>
  <div>
    <h1>sl1680 Local LLM</h1>
    <span>Qwen2.5-0.5B-Instruct (CPU)</span>
  </div>
  <button class="clear" type="button" onclick="clearChat()">대화 초기화</button>
</header>
<div id="chat"></div>
<form id="form">
  <div class="bar">
    <textarea id="input" rows="1" placeholder="질문을 입력하세요... (Enter 전송, Shift+Enter 줄바꿈)"></textarea>
    <button id="send" type="submit">전송</button>
  </div>
</form>
<script>
const chat = document.getElementById('chat');
const form = document.getElementById('form');
const input = document.getElementById('input');
const sendBtn = document.getElementById('send');
let history = [];

function addMsg(role, text) {
  const wrap = document.createElement('div');
  wrap.className = 'msg ' + (role === 'user' ? 'user' : 'bot');
  wrap.textContent = text;
  chat.appendChild(wrap);
  chat.scrollTop = chat.scrollHeight;
  return wrap;
}

function clearChat() {
  history = [];
  chat.innerHTML = '';
}

input.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault();
    form.requestSubmit();
  }
});

form.addEventListener('submit', async (e) => {
  e.preventDefault();
  const text = input.value.trim();
  if (!text || sendBtn.disabled) return;
  input.value = '';
  sendBtn.disabled = true;
  addMsg('user', text);
  history.push({ role: 'user', content: text });

  const botEl = addMsg('assistant', '...');
  let reply = '';
  try {
    const res = await fetch('/api/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ messages: history.slice(-8) })
    });
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buf = '';
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      const lines = buf.split('\\n');
      buf = lines.pop();
      for (const line of lines) {
        if (!line.startsWith('data: ')) continue;
        const payload = JSON.parse(line.slice(6));
        if (payload.delta) {
          reply += payload.delta;
          botEl.textContent = reply;
          chat.scrollTop = chat.scrollHeight;
        }
        if (payload.done) {
          const meta = document.createElement('div');
          meta.className = 'meta';
          meta.textContent = `${payload.tokens} tokens · ${payload.seconds}s (${payload.tok_s} tok/s)`;
          botEl.appendChild(meta);
        }
      }
    }
    history.push({ role: 'assistant', content: reply });
  } catch (err) {
    botEl.textContent = '오류: ' + err.message;
  } finally {
    sendBtn.disabled = false;
    input.focus();
  }
});
</script>
</body>
</html>
"""

class Handler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def do_GET(self):
        if self.path == "/" or self.path == "/index.html":
            body = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/health":
            body = b'{"status":"ok"}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path != "/api/chat":
            self.send_error(404)
            return
        length = int(self.headers.get("Content-Length", "0"))
        data = json.loads(self.rfile.read(length).decode("utf-8"))
        messages = data.get("messages", [])

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()

        t0 = time.time()
        tokens = 0
        max_tokens = int(data.get("max_tokens", 512))
        with llm_lock:
            for chunk in llm.create_chat_completion(
                messages=messages,
                max_tokens=max_tokens,
                temperature=0.7,
                stream=True,
            ):
                delta = chunk["choices"][0]["delta"].get("content", "")
                if delta:
                    tokens += 1
                    line = f"data: {json.dumps({'delta': delta}, ensure_ascii=False)}\n\n"
                    self.wfile.write(line.encode("utf-8"))
                    self.wfile.flush()
        dt = max(time.time() - t0, 0.01)
        done_line = f"data: {json.dumps({'done': True, 'tokens': tokens, 'seconds': round(dt, 2), 'tok_s': round(tokens/dt, 2)})}\n\n"
        self.wfile.write(done_line.encode("utf-8"))
        self.wfile.flush()

if __name__ == "__main__":
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"Listening on http://{HOST}:{PORT}", flush=True)
    server.serve_forever()
