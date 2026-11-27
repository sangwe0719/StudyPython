import asyncio
import streamlit as st
from transformers import AutoModelForCausalLM, AutoTokenizer
from googletrans import Translator

checkpoint = "HuggingFaceTB/SmolLM2-360M-Instruct"
device = "cpu"

@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    model = AutoModelForCausalLM.from_pretrained(checkpoint).to(device)
    return tokenizer, model

tokenizer, model = load_model()
async def translate_text(text, src, dest):
    async with Translator() as translator:
        result = await translator.translate(text, src=src, dest=dest)
        return result.text

st.title("Simple Chatting App")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

if prompt := st.chat_input("메시지를 입력하세요"):

    st.session_state.messages.append(
        {"role": "user", "content": prompt}
    )

    with st.chat_message("user"):
        st.write(prompt)

    eng = asyncio.run(translate_text(prompt, "ko", "en"))

    messages = [{"role": "user", "content": eng}]

    input_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )

    inputs = tokenizer.encode(
        input_text, return_tensors="pt"
    ).to(device)

    outputs = model.generate(
        inputs,
        max_new_tokens=100,
        temperature=0.2,
        top_p=0.9,
        do_sample=True
    )

    answer = tokenizer.decode(
        outputs[0][inputs.shape[-1]:],
        skip_special_tokens=True
    )

    kor = asyncio.run(translate_text(answer, "en", "ko"))

    with st.chat_message("assistant"):
        st.write(kor)

    st.session_state.messages.append(
        {"role": "assistant", "content": kor}
    )