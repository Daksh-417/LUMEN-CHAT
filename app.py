# app.py  —  LUMEN chatbot
# A simple, local chatbot built on a pretrained LLM, with a clean Streamlit UI.
# Run it with:  streamlit run app.py

# ── 1. IMPORTS ────────────────────────────────────────────────────────────────
import re                          # regular expressions (to clean the model's output)
import html                        # to safely show text without breaking the page
import streamlit as st             # the library that builds our web UI
import torch                       # PyTorch — the engine that runs the model
from transformers import pipeline  # the easy, all-in-one way to use a model

# ── 2. A TINY CLEANER ─────────────────────────────────────────────────────────
# Chat models are trained with hidden "control words" that mark where a speaker
# stops, e.g.  or <|im_end|>. They should never be shown to a human.
# This function deletes any of them if they sneak into the reply.
LEAK = re.compile(r"<\|(im_start|im_end|endoftext|eot_id|end_of_text|system|user|assistant)\|>")

def clean(text):
    """Remove control tokens, then trim outer spaces."""
    return LEAK.sub("", text).strip()

# ── 3. THE LOOK (one block of CSS = the whole "cool UI") ──────────────────────
# Everything visual lives here so the Python logic below stays short and simple.
CSS = """
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@700;800&family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap');
:root{--line:rgba(148,180,226,.14);--aqua:#39e0c8;--amber:#ffb454;--text:#e8eefb;--muted:#8ba1c0;}
html,body,[class*="css"]{font-family:'IBM Plex Sans',sans-serif;color:var(--text);}
.stApp{background:
  radial-gradient(1100px 620px at 8% -10%, rgba(57,224,200,.13), transparent 60%),
  radial-gradient(900px 700px at 100% 110%, rgba(255,180,84,.11), transparent 55%),
  linear-gradient(160deg,#0b1322,#0e1930 55%,#0b1120);background-attachment:fixed;}
.stApp::before{content:"";position:fixed;inset:0;pointer-events:none;
  background-image:linear-gradient(rgba(148,180,226,.05) 1px,transparent 1px),
                   linear-gradient(90deg,rgba(148,180,226,.05) 1px,transparent 1px);
  background-size:44px 44px;
  mask-image:radial-gradient(ellipse at 50% 0%,black 30%,transparent 78%);
  animation:drift 26s linear infinite;}
@keyframes drift{to{background-position:0 44px,44px 0}}
@keyframes rise{from{opacity:0;transform:translateY(10px)}to{opacity:1;transform:none}}
@keyframes spin{to{transform:rotate(360deg)}}
@keyframes bounce{30%{transform:translateY(-7px);opacity:.5}}
.brand{font-family:'Syne';font-weight:800;font-size:clamp(26px,3.4vw,40px);
  letter-spacing:.04em;padding:4px 2px 22px;animation:rise .6s ease both;}
.brand .logo{color:var(--aqua);display:inline-block;animation:spin 9s linear infinite;margin-right:8px;}
.brand .thin{color:var(--amber);}
.hint{font-family:'IBM Plex Mono';font-size:12.5px;letter-spacing:.14em;color:var(--muted);
  text-align:center;padding:34px 0 8px;animation:rise .8s ease both;}
[data-testid="stChatMessage"]{background:rgba(18,29,49,.55);border:1px solid var(--line);
  border-radius:14px;padding:14px 18px;margin-bottom:14px;transition:.25s;animation:rise .35s ease both;}
[data-testid="stChatMessage"]:hover{border-color:rgba(57,224,200,.45);transform:translateX(4px);}
.user-msg{background:linear-gradient(135deg,rgba(255,180,84,.16),rgba(255,180,84,.05));
  border:1px solid rgba(255,180,84,.35);border-radius:12px;padding:10px 14px;font-weight:500;display:inline-block;}
.dots span{display:inline-block;width:8px;height:8px;margin:0 3px;border-radius:50%;
  background:var(--aqua);animation:bounce 1.2s infinite;}
.dots span:nth-child(2){animation-delay:.15s;background:var(--amber);}
.dots span:nth-child(3){animation-delay:.3s;}
[data-testid="stChatInput"] textarea{background:rgba(18,29,49,.85)!important;
  border:1px solid var(--line)!important;border-radius:12px!important;font-size:15px!important;}
[data-testid="stChatInput"] textarea:focus{border-color:var(--aqua)!important;
  box-shadow:0 0 0 3px rgba(57,224,200,.15)!important;}
[data-testid="stChatInput"] button{background:linear-gradient(135deg,var(--aqua),#1fb6a4)!important;
  border:none!important;transition:.2s;}
[data-testid="stChatInput"] button:hover{transform:scale(1.1);box-shadow:0 0 16px rgba(57,224,200,.55);}
[data-testid="stSidebar"]{background:rgba(11,18,32,.72);border-right:1px solid var(--line);}
.side-title{font-family:'Syne';font-weight:700;font-size:13px;letter-spacing:.32em;color:var(--amber);margin:10px 0 20px;}
.stTextInput label,.stTextArea label,.stSlider label{color:var(--muted)!important;
  font-family:'IBM Plex Mono';font-size:11.5px!important;letter-spacing:.1em;text-transform:uppercase;}
[data-testid="stTextInput"] input,[data-testid="stTextArea"] textarea{background:rgba(18,29,49,.8)!important;
  border:1px solid var(--line)!important;color:var(--text)!important;border-radius:10px!important;}
[data-baseweb="slider"] [role="slider"]{background:var(--aqua)!important;border-color:var(--aqua)!important;}
div[data-testid="stButton"]>button,[data-testid="stDownloadButton"]>button{width:100%;background:transparent;
  border:1px solid var(--line);color:var(--text);border-radius:10px;font-weight:600;transition:.25s;}
div[data-testid="stButton"]>button:hover,[data-testid="stDownloadButton"]>button:hover{
  border-color:var(--amber);color:var(--amber);transform:translateY(-2px);}
.stats{font-family:'IBM Plex Mono';font-size:12px;color:var(--muted);border-top:1px dashed var(--line);
  padding-top:14px;margin-top:22px;line-height:2;}
.stats b{color:var(--aqua);font-weight:500;}
::-webkit-scrollbar{width:8px;}::-webkit-scrollbar-thumb{background:rgba(57,224,200,.35);border-radius:8px;}
"""

# ── 4. START THE PAGE ─────────────────────────────────────────────────────────
st.set_page_config(page_title="LUMEN", page_icon="◈", layout="centered")
st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)                 # apply the look
st.markdown('<div class="brand"><span class="logo">◈</span>LUMEN<span class="thin">CHAT</span></div>',
            unsafe_allow_html=True)                                          # the title (left aligned)

# The conversation is kept in session_state so it survives every rerun.
if "messages" not in st.session_state:
    st.session_state.messages = []

# ── 5. LOAD THE MODEL (cached, so it loads only once) ─────────────────────────
# pipeline() is the beginner-friendly shortcut. Instead of doing 5 steps by hand
# (load tokenizer → load model → tokenize → generate → decode), pipeline() does
# all of them for you and gives back one callable object, here named `bot`.
#
#   task you want          what to pass
#   ---------------------  ----------------------
#   chat / text gen        "text-generation"
#   summarization          "summarization"
#   translation            "translation_en_to_fr"
#   sentiment              "sentiment-analysis"
#
@st.cache_resource(show_spinner=False)
def load(model_id):
    device = 0 if torch.cuda.is_available() else -1        # 0 = GPU, -1 = CPU
    return pipeline("text-generation", model=model_id, device=device,
                    model_kwargs={"torch_dtype": "auto"})  # auto = saves GPU memory

# Turn the chat history into the text format the model expects.
def make_prompt(bot, messages):
    tok = bot.tokenizer
    if getattr(tok, "chat_template", None):                # chat models have this
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return "\n".join(f"{m['role']}: {m['content']}" for m in messages) + "\nassistant:"  # plain fallback

# ── 6. SIDEBAR = the only controls you need ───────────────────────────────────
with st.sidebar:
    st.markdown('<div class="side-title">SETTINGS</div>', unsafe_allow_html=True)
    model_id = st.text_input("Model", "Qwen/Qwen2.5-0.5B-Instruct")         # pick any HF model

    with st.expander("persona & sampling"):                                  # tucked away to stay clean
        persona = st.text_area("Persona", "You are a helpful, concise assistant.", height=80)
        temp    = st.slider("Temperature", 0.0, 1.5, 0.7, 0.1)              # 0 = focused, high = creative
        max_new = st.slider("Max tokens", 32, 1024, 256, 32)                # how long a reply can be

    st.divider()
    c1, c2 = st.columns(2)
    if c1.button("✕ clear"):                                                # wipe the chat
        st.session_state.messages = []
        st.rerun()
    log = "\n".join(f"**{m['role']}**: {m['content']}" for m in st.session_state.messages)
    c2.download_button("⬇ export", log, "lumen-chat.md", "text/markdown")   # save the chat

    st.markdown(f'<div class="stats">model&nbsp;&nbsp;<b>{model_id.split("/")[-1]}</b><br>'
                f'device&nbsp;&nbsp;<b>{"gpu" if torch.cuda.is_available() else "cpu"}</b><br>'
                f'turns&nbsp;&nbsp;&nbsp;<b>{len(st.session_state.messages)}</b></div>',
                unsafe_allow_html=True)

# ── 7. SHOW THE HISTORY ───────────────────────────────────────────────────────
if not st.session_state.messages:
    st.markdown('<div class="hint">◇ ask anything — your local model answers below ◇</div>',
                unsafe_allow_html=True)

for m in st.session_state.messages:
    with st.chat_message(m["role"], avatar="🔥" if m["role"] == "user" else "💠"):
        if m["role"] == "user":
            st.markdown(f'<div class="user-msg">{html.escape(m["content"])}</div>', unsafe_allow_html=True)
        else:
            st.markdown(html.escape(m["content"]))

# ── 8. THE CHAT LOOP ──────────────────────────────────────────────────────────
if prompt := st.chat_input("Message LUMEN…"):
    st.session_state.messages.append({"role": "user", "content": prompt})    # remember the question
    with st.chat_message("user", avatar="🔥"):                               # draw the question
        st.markdown(f'<div class="user-msg">{html.escape(prompt)}</div>', unsafe_allow_html=True)

    bot = load(model_id)                                                     # load once, then reuse

    with st.chat_message("assistant", avatar="💠"):                          # draw the answer box
        thinking = st.empty()                                                # a placeholder we update
        thinking.markdown('<div class="dots"><span></span><span></span><span></span></div>',
                          unsafe_allow_html=True)                            # animated "thinking…" dots

        # Build the full conversation (persona + history) and ask the model.
        convo = [{"role": "system", "content": persona}] + st.session_state.messages
        out = bot(make_prompt(bot, convo),
                  max_new_tokens=max_new,
                  do_sample=temp > 0,                                        # temp 0 = no randomness
                  temperature=temp,
                  return_full_text=False,                                    # give back ONLY the new reply
                  pad_token_id=bot.tokenizer.eos_token_id)

        reply = clean(out[0]["generated_text"])                              # strip any control tokens
        thinking.markdown(html.escape(reply) if reply else "_no response_")  # replace dots with the reply

    st.session_state.messages.append({"role": "assistant", "content": reply})  # remember the answer
