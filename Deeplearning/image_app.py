
import streamlit as st
import ollama

st.title("Image Description App")

uploaded_file = st.file_uploader(
    "이미지를 업로드하세요",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    st.image(uploaded_file, caption="Uploaded Image")

    if st.button("이미지 분석"):
        response = ollama.chat(
            model="gemma3:4b",
            messages=[
                {
                    "role": "user",
                    "content": "이 이미지를 한국어와 영어로 각각 설명해줘.",
                    "images": [uploaded_file.getvalue()]
                }
            ]
        )

        st.subheader("이미지 분석 결과")
        st.write(response["message"]["content"])
