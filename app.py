# app.py — LUMEN · local LLM chat   |   run:  streamlit run app.py
import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

st.set_page_config(page_title="LUMEN", page_icon="◈")

# --- compact dark theme (one string, ignore if you don't care about looks) ---
st.markdown("""<style>
.stApp{background:linear-gradient(160deg,#0b1322,#0e1930);color:#e8eefb}
body,[class*="css"]{color:#e8eefb}
h1{color:#39e0c8;letter-spacing:.04em}
[data-testid="stChatMessage"]{background:#121d31;border:1px solid #1f2c44;border-radius:14px}
[data-testid="stChatInput"] textarea{background:#121d31;color:#e8eefb;border:1px solid #1f2c44}
[data-testid="stChatInput"] button{background:#39e0c8;border:none}
[data-testid="stSidebar"]{background:#0b1322;border-right:1px solid #1f2c44}
</style>""", unsafe_allow_html=True)

# --- model choices (beginner friendly: pick from a list) ---
MODELS = {
    "Qwen2.5 0.5B  · tiny & fast": "Qwen/Qwen2.5-0.5B-Instruct",
    "TinyLlama 1.1B · cpu friendly": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    "Phi-3 mini · smarter": "microsoft/Phi-3-mini-4k-instruct",
}

@st.cache_resource                       # load once, keep in memory
def load(name):
    tok = AutoTokenizer.from_pretrained(name)
    mdl = AutoModelForCausalLM.from_pretrained(name, torch_dtype="auto", device_map="auto")
    if tok.pad_token is None:            # some models need this set
        tok.pad_token = tok.eos_token
    return tok, mdl

# --- sidebar: the only settings we keep ---
with st.sidebar:
    st.header("⚙ Settings")
    pick    = st.selectbox("Model", list(MODELS))
    persona = st.text_area("Persona", "You are a helpful, concise assistant.", height=80)
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()

st.title("◈ LUMEN")

if "messages" not in st.session_state:
    st.session_state.messages = []

# --- show chat history ---
for m in st.session_state.messages:
    with st.chat_message(m["role"], avatar="🔥" if m["role"] == "user" else "💠"):
        st.write(m["content"])

# --- handle a new message ---
if q := st.chat_input("Message LUMEN…"):
    st.session_state.messages.append({"role": "user", "content": q})
    with st.chat_message("user", avatar="🔥"):
        st.write(q)

    tok, mdl = load(MODELS[pick])

    # build the prompt the model expects (system + history + new question)
    convo  = [{"role": "system", "content": persona}] + st.session_state.messages
    prompt = (tok.apply_chat_template(convo, tokenize=False, add_generation_prompt=True)
              if tok.chat_template else
              "\n".join(f"{x['role']}: {x['content']}" for x in convo) + "\nassistant:")
    inputs = tok(prompt, return_tensors="pt").to(mdl.device)

    # generate, then decode the WHOLE reply at once -> spaces + no <|im_end|>
    with st.chat_message("assistant", avatar="💠"):
        with st.spinner("thinking…"):
            out = mdl.generate(**inputs, max_new_tokens=256, do_sample=True,
                               temperature=0.7, pad_token_id=tok.pad_token_id)
        reply = tok.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
        st.write(reply)

    st.session_state.messages.append({"role": "assistant", "content": reply})
