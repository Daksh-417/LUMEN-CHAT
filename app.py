# app.py — LUMEN · local pretrained LLM chat with live streaming UI
# pip install -r requirements.txt  ·  run: streamlit run app.py

import html
import queue
import re
import threading

import streamlit as st
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextStreamer

st.set_page_config(page_title="LUMEN · local LLM chat", page_icon="◈", layout="centered")

USER_AV = "🔥"   # you
BOT_AV  = "💠"   # bot

# any ChatML / control token that should never reach the screen
_LEAK = re.compile(
    r"<\|(?:(?:im_)?(?:start|end)|endoftext|end_of_text|eot_id|system|user|assistant|pad|eos)\|>"
)
def clean(text: str) -> str:
    return _LEAK.sub("", text).strip()

# ─────────────────────────── theme / ambient UI ───────────────────────────
CSS = """
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@600;700;800&family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap');
:root{--line:rgba(148,180,226,.14);--aqua:#39e0c8;--amber:#ffb454;--text:#e8eefb;--muted:#8ba1c0;}
html,body,[class*="css"]{font-family:'IBM Plex Sans',sans-serif;color:var(--text);}
h1,h2,h3{font-family:'Syne',sans-serif;}

.stApp{background:
  radial-gradient(1100px 620px at 8% -10%, rgba(57,224,200,.13), transparent 60%),
  radial-gradient(900px 700px at 100% 110%, rgba(255,180,84,.11), transparent 55%),
  linear-gradient(160deg,#0b1322 0%,#0e1930 55%,#0b1120 100%);
  background-attachment:fixed;}
.stApp::before{content:"";position:fixed;inset:0;pointer-events:none;z-index:0;
  background-image:linear-gradient(rgba(148,180,226,.05) 1px,transparent 1px),
                   linear-gradient(90deg,rgba(148,180,226,.05) 1px,transparent 1px);
  background-size:44px 44px;
  -webkit-mask-image:radial-gradient(ellipse at 50% 0%,black 30%,transparent 78%);
  mask-image:radial-gradient(ellipse at 50% 0%,black 30%,transparent 78%);
  animation:gridDrift 26s linear infinite;}
@keyframes gridDrift{to{background-position:0 44px,44px 0}}
@keyframes rise{from{opacity:0;transform:translateY(10px)}to{opacity:1;transform:none}}
@keyframes spin{to{transform:rotate(360deg)}}
@keyframes bounce{30%{transform:translateY(-7px);opacity:.5}}
@keyframes blink{50%{opacity:0}}

.topbar{padding:4px 2px 22px;animation:rise .6s ease both;}
.brand{font-family:'Syne';font-weight:800;font-size:clamp(26px,3.4vw,40px);letter-spacing:.04em;}
.brand .logo{color:var(--aqua);display:inline-block;animation:spin 9s linear infinite;margin-right:8px;}
.brand .thin{color:var(--amber);font-weight:600;}

.hint{font-family:'IBM Plex Mono';font-size:12.5px;letter-spacing:.14em;color:var(--muted);
  text-align:center;padding:34px 0 8px;animation:rise .8s ease both;}

[data-testid="stChatMessage"]{background:rgba(18,29,49,.55);border:1px solid var(--line);border-radius:14px;
  padding:14px 18px;margin-bottom:14px;transition:border-color .25s,transform .25s;animation:rise .35s ease both;}
[data-testid="stChatMessage"]:hover{border-color:rgba(57,224,200,.45);transform:translateX(4px);}
.user-msg{background:linear-gradient(135deg,rgba(255,180,84,.16),rgba(255,180,84,.05));
  border:1px solid rgba(255,180,84,.35);border-radius:12px;padding:10px 14px;font-weight:500;display:inline-block;}
.dots span{display:inline-block;width:8px;height:8px;margin:0 3px;border-radius:50%;background:var(--aqua);animation:bounce 1.2s infinite;}
.dots span:nth-child(2){animation-delay:.15s;background:var(--amber);}
.dots span:nth-child(3){animation-delay:.3s;}
.caret{color:var(--aqua);animation:blink 1s steps(2) infinite;margin-left:2px;}

[data-testid="stChatInput"] textarea{background:rgba(18,29,49,.85)!important;border:1px solid var(--line)!important;
  border-radius:12px!important;font-size:15px!important;transition:border .25s,box-shadow .25s;}
[data-testid="stChatInput"] textarea:focus{border-color:var(--aqua)!important;box-shadow:0 0 0 3px rgba(57,224,200,.15)!important;}
[data-testid="stChatInput"] button{background:linear-gradient(135deg,var(--aqua),#1fb6a4)!important;border:none!important;transition:transform .2s,box-shadow .2s;}
[data-testid="stChatInput"] button:hover{transform:scale(1.1);box-shadow:0 0 16px rgba(57,224,200,.55);}

[data-testid="stSidebar"]{background:rgba(11,18,32,.72);border-right:1px solid var(--line);}
.side-title{font-family:'Syne';font-weight:700;font-size:13px;letter-spacing:.32em;color:var(--amber);margin:10px 0 20px;}
.stTextInput label,.stTextArea label,.stSlider label{color:var(--muted)!important;
  font-family:'IBM Plex Mono';font-size:11.5px!important;letter-spacing:.1em;text-transform:uppercase;}
[data-testid="stTextInput"] input,[data-testid="stTextArea"] textarea{background:rgba(18,29,49,.8)!important;
  border:1px solid var(--line)!important;color:var(--text)!important;border-radius:10px!important;transition:border .25s,box-shadow .25s;}
[data-testid="stTextInput"] input:focus,[data-testid="stTextArea"] textarea:focus{border-color:var(--aqua)!important;box-shadow:0 0 0 3px rgba(57,224,200,.12)!important;}
[data-baseweb="slider"] [role="slider"]{background:var(--aqua)!important;border-color:var(--aqua)!important;}
[data-testid="stExpander"]{background:rgba(18,29,49,.5);border:1px solid var(--line);border-radius:12px;}

div[data-testid="stButton"]>button,[data-testid="stDownloadButton"]>button{width:100%;background:transparent;
  border:1px solid var(--line);color:var(--text);border-radius:10px;font-weight:600;transition:.25s;}
div[data-testid="stButton"]>button:hover,[data-testid="stDownloadButton"]>button:hover{
  border-color:var(--amber);color:var(--amber);transform:translateY(-2px);box-shadow:0 6px 18px rgba(255,180,84,.15);}

.stats{font-family:'IBM Plex Mono';font-size:12px;color:var(--muted);border-top:1px dashed var(--line);
  padding-top:14px;margin-top:22px;line-height:2;}
.stats b{color:var(--aqua);font-weight:500;}
::-webkit-scrollbar{width:8px;height:8px;}
::-webkit-scrollbar-thumb{background:rgba(57,224,200,.35);border-radius:8px;}
::-webkit-scrollbar-thumb:hover{background:rgba(57,224,200,.6);}
"""
st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)

DOTS = '<div class="dots"><span></span><span></span><span></span></div>'
CARET = '<span class="caret">▍</span>'

# ─────────────────────────── model plumbing ───────────────────────────
class QueueStreamer(TextStreamer):
    """Decoded tokens → queue, with special/control tokens hidden."""
    def __init__(self, tokenizer):
        super().__init__(tokenizer, skip_prompt=True, skip_special_tokens=True)
        self.q = queue.Queue()
        self.error = None

    def on_finalized_text(self, text, stream_end=False):
        self.q.put(text)
        if stream_end:
            self.q.put(None)

def _stop_ids(tok):
    ids = {tok.eos_token_id}
    for t in ["<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<|end_of_text|>"]:
        i = tok.convert_tokens_to_ids(t)
        if i is not None and i != tok.unk_token_id:
            ids.add(i)
    return sorted(ids)

@st.cache_resource(show_spinner=False)
def load_model(model_id):
    tok = AutoTokenizer.from_pretrained(model_id)
    mdl = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype="auto", device_map="auto")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok, mdl, _stop_ids(tok)

def build_prompt(tok, messages):
    if getattr(tok, "chat_template", None):
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return "\n".join(f"{m['role']}: {m['content']}" for m in messages) + "\nassistant:"

def start_generation(tok, mdl, stop_ids, messages, temp, top_p, max_new):
    streamer = QueueStreamer(tok)
    inputs = tok(build_prompt(tok, messages), return_tensors="pt").to(next(mdl.parameters()).device)
    kwargs = dict(max_new_tokens=max_new, pad_token_id=tok.pad_token_id,
                  eos_token_id=stop_ids, streamer=streamer)
    if temp > 0:
        kwargs.update(do_sample=True, temperature=temp, top_p=top_p)
    def _run():
        try:
            with torch.no_grad():
                mdl.generate(**inputs, **kwargs)
        except Exception as e:
            streamer.error = e
            streamer.q.put(None)
    threading.Thread(target=_run, daemon=True).start()
    return streamer

# ─────────────────────────── header ───────────────────────────
st.markdown('<div class="topbar"><div class="brand">'
            '<span class="logo">◈</span>LUMEN<span class="thin">CHAT</span></div></div>',
            unsafe_allow_html=True)

if "messages" not in st.session_state:
    st.session_state.messages = []

# ─────────────────────────── sidebar (slim) ───────────────────────────
with st.sidebar:
    st.markdown('<div class="side-title">SETTINGS</div>', unsafe_allow_html=True)
    model_id = st.text_input("Model", value="Qwen/Qwen2.5-0.5B-Instruct",
                             help="Any HF chat model, e.g. TinyLlama-1.1B-Chat-v1.0, microsoft/Phi-3-mini-4k-instruct")

    with st.expander("sampling & persona", expanded=False):
        temp = st.slider("Temperature", 0.0, 1.5, 0.7, 0.05)
        top_p = st.slider("Top-p", 0.1, 1.0, 0.9, 0.05)
        max_new = st.slider("Max new tokens", 32, 1024, 256, 32)
        system = st.text_area("System prompt", "You are a helpful, concise assistant.", height=90)
    if "system" not in dir():           # defaults if expander never opened
        temp, top_p, max_new, system = 0.7, 0.9, 256, "You are a helpful, concise assistant."

    st.divider()
    c1, c2 = st.columns(2)
    if c1.button("✕ clear"):
        st.session_state.messages = []
        st.rerun()
    transcript = "\n".join(f"**{m['role']}**: {m['content']}\n" for m in st.session_state.messages)
    c2.download_button("⬇ export", transcript, file_name="lumen-chat.md", mime="text/markdown")

    loaded = st.session_state.get("loaded_model")
    device = st.session_state.get("device", "—")
    st.markdown(f'<div class="stats">model&nbsp;&nbsp;<b>{loaded.split("/")[-1] if loaded else "—"}</b><br>'
                f'device&nbsp;&nbsp;<b>{device}</b><br>turns&nbsp;&nbsp;&nbsp;<b>{len(st.session_state.messages)}</b></div>',
                unsafe_allow_html=True)

# ─────────────────────────── history ───────────────────────────
if not st.session_state.messages:
    st.markdown('<div class="hint">◇ ask anything — replies stream live from your local model ◇</div>',
                unsafe_allow_html=True)

for m in st.session_state.messages:
    with st.chat_message(m["role"], avatar=USER_AV if m["role"] == "user" else BOT_AV):
        if m["role"] == "user":
            st.markdown(f'<div class="user-msg">{html.escape(m["content"])}</div>', unsafe_allow_html=True)
        else:
            st.markdown(html.escape(m["content"]), unsafe_allow_html=True)

# ─────────────────────────── chat loop ───────────────────────────
if prompt := st.chat_input("Message LUMEN…"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user", avatar=USER_AV):
        st.markdown(f'<div class="user-msg">{html.escape(prompt)}</div>', unsafe_allow_html=True)

    if st.session_state.get("loaded_model") != model_id:
        with st.status(f"⚡ loading {model_id}…", expanded=True) as s:
            tok, mdl, stop_ids = load_model(model_id)
            st.session_state.tok, st.session_state.mdl, st.session_state.stop_ids = tok, mdl, stop_ids
            st.session_state.loaded_model = model_id
            st.session_state.device = str(next(mdl.parameters()).device)
            s.update(label=f"{model_id.split('/')[-1]} ready on {st.session_state.device}", state="complete")
    tok, mdl, stop_ids = st.session_state.tok, st.session_state.mdl, st.session_state.stop_ids

    convo = [{"role": "system", "content": system}] + st.session_state.messages

    with st.chat_message("assistant", avatar=BOT_AV):
        ph = st.empty()
        ph.markdown(DOTS, unsafe_allow_html=True)
        streamer = start_generation(tok, mdl, stop_ids, convo, temp, top_p, max_new)
        reply = ""
        for piece in iter(streamer.q.get, None):
            piece = clean(piece)
            if not piece:
                continue
            reply += piece
            ph.markdown(html.escape(reply) + CARET, unsafe_allow_html=True)
        reply = clean(reply)
        ph.markdown(html.escape(reply) if reply else "_no response_")
        if streamer.error:
            st.error(f"Generation failed: {streamer.error}")

    st.session_state.messages.append({"role": "assistant", "content": reply})
