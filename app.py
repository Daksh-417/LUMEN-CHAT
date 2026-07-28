"""
◈ LUMEN CHAT — a real LLM chatbot that runs entirely on your machine.

    brain  → an open-weight Hugging Face chat model (Qwen by default)
    face   → this Streamlit app
    bridge → transformers' text-generation pipeline

Run:  streamlit run lumen_chat.py
First launch downloads the model (~1 GB for Qwen 0.5B) — after that it's cached.
"""

import re
from datetime import date

import streamlit as st
import torch
from transformers import pipeline

# ──────────────────────────── 1 · PAGE + THEME ────────────────────────────

st.set_page_config(page_title="Lumen Chat", page_icon="◈")

THEME = """
@import url("https://fonts.googleapis.com/css2?family=Unbounded:wght@500;700;900&family=Sora:wght@400;600;700&display=swap");

:root{
  --navy-deep:#060b1e;  --panel:rgba(14,23,56,.72);  --line:rgba(122,144,222,.18);
  --amber:#ffc46b;      --amber-soft:rgba(255,196,107,.16);
  --cyan:#6be1ff;       --ink:#e9edff;               --muted:#8f9ac2;
}

/* base */
html, body, [class*="css"]{ font-family:"Sora",sans-serif; }
.stApp{ background-color:var(--navy-deep); color:var(--ink); }
section[data-testid="stMain"], .stApp > section.main > div,
[data-testid="stHeader"]{ background:transparent !important; }

/* ambient layer 1 · drifting grid */
.stApp::before{
  content:""; position:fixed; inset:-90px; z-index:0; pointer-events:none;
  background-image:
    linear-gradient(rgba(107,225,255,.05) 1px, transparent 1px),
    linear-gradient(90deg, rgba(107,225,255,.05) 1px, transparent 1px);
  background-size:46px 46px;
  animation:grid-drift 70s linear infinite;
}
@keyframes grid-drift{ to{ transform:translate(46px,46px); } }

/* ambient layer 2 · breathing corner glows */
.stApp::after{
  content:""; position:fixed; inset:0; z-index:0; pointer-events:none;
  background:
    radial-gradient(640px 420px at 6% -8%,  rgba(255,186,92,.17), transparent 65%),
    radial-gradient(780px 540px at 102% 108%, rgba(72,198,255,.14), transparent 65%);
  animation:breathe 9s ease-in-out infinite alternate;
}
@keyframes breathe{ from{ opacity:.65; } to{ opacity:1; } }

.stApp > section.main{ position:relative; z-index:1; }
section[data-testid="stSidebar"]{
  position:relative; z-index:2;
  background:rgba(6,10,26,.9); border-right:1px solid var(--line);
}
section[data-testid="stSidebar"] .block-container{ padding-top:2.4rem; }

/* header */
.lumen-header{ display:flex; align-items:center; gap:18px; margin:6px 0 28px; }
.lumen-logo{
  width:58px; height:58px; flex:none; display:grid; place-items:center;
  font-size:28px; color:var(--amber);
  border:1px solid rgba(255,196,107,.45); border-radius:16px;
  background:linear-gradient(160deg, rgba(255,196,107,.15), rgba(255,196,107,.02));
  box-shadow:0 0 26px -6px rgba(255,196,107,.55), inset 0 0 18px rgba(255,196,107,.12);
}
.lumen-logo span{ display:inline-block; animation:spin 14s linear infinite; }
.lumen-logo:hover span{ animation-duration:2.2s; }        /* spins up on hover */
@keyframes spin{ to{ transform:rotate(360deg); } }

.lumen-title{
  font-family:"Unbounded",sans-serif; font-weight:900; line-height:1;
  font-size:clamp(26px,4vw,38px); letter-spacing:.05em;
}
.lumen-title b{ color:var(--amber); text-shadow:0 0 24px rgba(255,196,107,.55); }
.lumen-sub{
  margin-top:9px; display:flex; align-items:center; gap:9px; flex-wrap:wrap;
  font-size:11.5px; letter-spacing:.16em; text-transform:uppercase; color:var(--muted);
}
.lumen-sub code{
  text-transform:none; letter-spacing:.02em; font-size:11px;
  color:var(--amber); background:var(--amber-soft);
  border:1px solid rgba(255,196,107,.3); border-radius:6px; padding:2px 8px;
}
.pulse{ width:8px; height:8px; border-radius:50%; background:#5df0a8; display:inline-block; animation:ping 2.2s infinite; }
@keyframes ping{
  0%{ box-shadow:0 0 0 0 rgba(93,240,168,.55); }
  70%{ box-shadow:0 0 0 9px rgba(93,240,168,0); }
  100%{ box-shadow:0 0 0 0 rgba(93,240,168,0); }
}

/* message cards — hover-reactive */
[data-testid="stChatMessage"]{
  background:var(--panel); border:1px solid var(--line); border-radius:14px;
  padding:6px 10px; margin-bottom:6px; backdrop-filter:blur(6px);
  animation:rise .45s ease;
  transition:transform .25s ease, border-color .25s ease, box-shadow .25s ease;
}
[data-testid="stChatMessage"]:hover{
  transform:translateY(-3px); border-color:rgba(255,196,107,.45);
  box-shadow:0 14px 34px -16px rgba(0,0,0,.7), 0 0 22px -8px rgba(255,196,107,.35);
}
@keyframes rise{ from{ opacity:0; transform:translateY(12px); } }

[data-testid="stChatMessage"] p{ font-size:15px; }
.stMarkdown code, [data-testid="stChatMessage"] code{
  color:var(--cyan); background:rgba(107,225,255,.08); border-radius:5px; padding:1px 6px; font-size:13px;
}
pre{ background:rgba(6,10,26,.92) !important; border:1px solid var(--line); border-radius:10px; }

/* animated "thinking" dots */
.thinking{ display:flex; gap:7px; padding:10px 4px; }
.thinking span{
  width:9px; height:9px; border-radius:50%; background:var(--amber);
  box-shadow:0 0 10px rgba(255,196,107,.8); animation:hop 1.1s ease-in-out infinite;
}
.thinking span:nth-child(2){ background:var(--cyan); box-shadow:0 0 10px rgba(107,225,255,.8); animation-delay:.18s; }
.thinking span:nth-child(3){ animation-delay:.36s; }
@keyframes hop{ 0%,100%{ transform:translateY(0); opacity:.35; } 45%{ transform:translateY(-7px); opacity:1; } }

/* empty-state hint */
.empty-hint{
  margin-top:28px; padding:36px 22px; text-align:center;
  color:var(--muted); font-size:14.5px; letter-spacing:.03em;
  border:1px dashed rgba(122,144,222,.35); border-radius:14px;
  animation:breathe 5s ease-in-out infinite alternate;
}
.empty-hint b{ color:var(--amber); font-weight:600; }

/* chat input */
[data-testid="stBottom"]{ background:linear-gradient(180deg, transparent, rgba(6,11,30,.94) 45%) !important; }
[data-testid="stChatInput"] textarea{
  background:rgba(11,19,48,.92) !important; border:1px solid var(--line) !important;
  border-radius:12px !important; color:var(--ink) !important;
  transition:border-color .25s, box-shadow .25s;
}
[data-testid="stChatInput"] textarea:focus{
  border-color:rgba(255,196,107,.6) !important;
  box-shadow:0 0 0 3px rgba(255,196,107,.14), 0 0 26px -8px rgba(255,196,107,.45) !important;
}
[data-testid="stChatInput"] textarea::placeholder{ color:var(--muted); }
[data-testid="stChatInput"] button{ background:var(--amber-soft) !important; border:1px solid rgba(255,196,107,.4) !important; transition:box-shadow .25s; }
[data-testid="stChatInput"] button:hover{ box-shadow:0 0 18px -4px rgba(255,196,107,.65) !important; }
[data-testid="stChatInput"] button svg{ fill:var(--amber); }

/* sidebar · control deck */
.deck-title{
  font-family:"Unbounded",sans-serif; font-weight:700; font-size:12.5px;
  letter-spacing:.3em; color:var(--cyan); margin:-4px 0 20px;
  text-shadow:0 0 18px rgba(107,225,255,.5);
}
label{ color:var(--muted) !important; font-size:11px !important; letter-spacing:.14em; text-transform:uppercase; }
.stTextInput input{
  background:rgba(11,19,48,.85) !important; border:1px solid var(--line) !important;
  border-radius:10px !important; color:var(--ink) !important;
  transition:border-color .25s, box-shadow .25s;
}
.stTextInput input:focus{ border-color:rgba(107,225,255,.6) !important; box-shadow:0 0 0 3px rgba(107,225,255,.12) !important; }
[data-baseweb="slider"] > div > div > div{ background:var(--amber) !important; }
[data-baseweb="slider"] [role="slider"]{
  background:#0b1330 !important; border:2px solid var(--amber) !important;
  box-shadow:0 0 12px -2px rgba(255,196,107,.7); transition:transform .2s;
}
[data-baseweb="slider"] [role="slider"]:hover{ transform:scale(1.18); }

.stButton > button, [data-testid="stDownloadButton"] > button{
  width:100%;
  background:linear-gradient(180deg, rgba(255,196,107,.16), rgba(255,196,107,.04)) !important;
  border:1px solid rgba(255,196,107,.42) !important; border-radius:10px !important;
  color:var(--amber) !important;
  font-family:"Sora",sans-serif; font-weight:600; font-size:11px;
  letter-spacing:.1em; text-transform:uppercase;
  transition:transform .22s ease, box-shadow .22s ease, border-color .22s ease;
}
.stButton > button:hover, [data-testid="stDownloadButton"] > button:hover{
  transform:translateY(-2px); border-color:var(--amber) !important;
  box-shadow:0 8px 22px -10px rgba(255,196,107,.55);
}

hr{ border-color:var(--line) !important; opacity:.6; }
[data-testid="stExpander"]{ background:rgba(11,19,48,.6); border:1px solid var(--line); border-radius:12px; }
[data-testid="stExpander"] summary{ color:var(--cyan) !important; font-weight:600; letter-spacing:.05em; }
[data-testid="stStatus"]{ background:rgba(11,19,48,.6); border-radius:12px; }

/* chrome */
#MainMenu, footer{ visibility:hidden; }
::selection{ background:rgba(255,196,107,.35); }
::-webkit-scrollbar{ width:9px; height:9px; }
::-webkit-scrollbar-track{ background:transparent; }
::-webkit-scrollbar-thumb{ background:rgba(122,144,222,.28); border-radius:99px; }
::-webkit-scrollbar-thumb:hover{ background:rgba(255,196,107,.5); }
"""

st.markdown(f"<style>{THEME}</style>", unsafe_allow_html=True)

# ──────────────────────────── 2 · MEMORY ────────────────────────────

if "messages" not in st.session_state:
    st.session_state.messages = []          # [{"role": ..., "content": ...}, ...]

# ──────────────────────── 3 · CONTROL DECK (sidebar) ────────────────────────

with st.sidebar:
    st.markdown('<p class="deck-title">◈ CONTROL DECK</p>', unsafe_allow_html=True)

    model_id = st.text_input(
        "Brain (model id)", value="Qwen/Qwen2.5-0.5B-Instruct",
        help="Any chat/instruct model on Hugging Face works here.",
    )
    persona = st.text_input(
        "Persona",
        value="You are Lumen, a warm, sharp assistant running fully offline. Keep answers clear and concise.",
    )
    temperature = st.slider("Temperature · creativity", 0.0, 1.5, 0.7, 0.05)
    max_tokens  = st.slider("Max new tokens · length", 64, 1024, 256, 32)

    st.divider()
    left, right = st.columns(2)
    with left:
        if st.button("Clear chat"):
            st.session_state.messages = []
            st.rerun()
    with right:
        transcript = "\n\n".join(
            f"**{'You' if m['role'] == 'user' else '◈ Lumen'}:** {m['content']}"
            for m in st.session_state.messages
        ) or "_Empty conversation._"
        st.download_button(
            "Export .md",
            data=f"# ◈ Lumen Chat — {date.today()}\n\n{transcript}",
            file_name=f"lumen-chat-{date.today()}.md",
            mime="text/markdown",
        )

    st.divider()
    with st.expander("Under the hood"):
        st.markdown(
            "**brain** — an open-weight decoder-only transformer  \n"
            "**bridge** — `pipeline('text-generation')` hides tokenize → generate → decode  \n"
            "**face** — Streamlit + one hand-styled CSS block  \n"
            "**memory** — `st.session_state.messages`, re-sent every turn"
        )

# ──────────────────────── 4 · WAKE THE BRAIN ────────────────────────

@st.cache_resource                            # load once per model id, reuse every rerun
def load_brain(model_id):
    device = 0 if torch.cuda.is_available() else -1     # 0 = first GPU, -1 = CPU
    # tip: add torch_dtype=torch.float16 to halve memory if you have a GPU
    return pipeline("text-generation", model=model_id, device=device)

with st.sidebar:
    try:
        with st.status("warming up the brain…"):
            brain = load_brain(model_id)
    except Exception as error:
        st.error(f"Could not load **{model_id}** — check the id and your connection.\n\n{error}")
        st.stop()

# ──────────────────────────── 5 · HEADER ────────────────────────────

st.markdown(f"""
<div class="lumen-header">
  <div class="lumen-logo"><span>◈</span></div>
  <div>
    <div class="lumen-title">LUMEN<b>CHAT</b></div>
    <div class="lumen-sub">
      <span class="pulse"></span> local · private · no cloud <code>{model_id}</code>
    </div>
  </div>
</div>
""", unsafe_allow_html=True)

# ──────────────────────────── 6 · HELPERS ────────────────────────────

def clean_reply(text):
    """Strip leaked control tokens like <|im_end|> before text hits the screen."""
    return re.sub(r"<\|.*?\|>", "", text).strip()

def think(history):
    """Format persona + full history with the model's own chat template, generate one reply."""
    chat = [{"role": "system", "content": persona}] + history
    prompt = brain.tokenizer.apply_chat_template(
        chat, tokenize=False, add_generation_prompt=True
    )
    settings = {"max_new_tokens": max_tokens, "return_full_text": False}
    if temperature > 0:                       # temperature 0 → greedy, no sampling
        settings["do_sample"] = True
        settings["temperature"] = temperature
    output = brain(prompt, **settings)
    return clean_reply(output[0]["generated_text"])


# ──────────────────────────── 7 · THE CHAT ────────────────────────────

THINKING = '<div class="thinking"><span></span><span></span><span></span></div>'

# Streamlit only accepts real emojis (or image URLs) as avatars —
# symbols like ◈ / ✧ make it crash, so we use the closest emoji twins.
AVATAR = {"assistant": "💠", "user": "🧑‍🚀"}

# 7a · replay everything remembered so far
for note in st.session_state.messages:
    with st.chat_message(note["role"], avatar=AVATAR[note["role"]]):
        st.markdown(note["content"])

if not st.session_state.messages:
    st.markdown(
        '<div class="empty-hint">The brain is warm and fully offline — '
        "<b>ask anything</b>. Nothing you type leaves this machine.</div>",
        unsafe_allow_html=True,
    )

# 7b · new message?
user_text = st.chat_input("Ask your local brain…")

if user_text:
    st.session_state.messages.append({"role": "user", "content": user_text})
    with st.chat_message("user", avatar=AVATAR["user"]):
        st.markdown(user_text)

    slot = st.chat_message("assistant", avatar=AVATAR["assistant"]).empty()
    slot.markdown(THINKING, unsafe_allow_html=True)     # dots while the brain works

    try:
        reply = think(st.session_state.messages)
    except Exception as error:
        reply = f"⚠️ Generation hiccup: `{error}`"

    slot.markdown(reply)                                # dots → real answer
    st.session_state.messages.append({"role": "assistant", "content": reply})
