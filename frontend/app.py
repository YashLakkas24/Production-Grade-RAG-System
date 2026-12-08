import requests
import streamlit as st

API_URL = "http://127.0.0.1:8000"

st.title("Ask the Knowledge Base")

question = st.text_input("Ask a question")

if st.button("Ask"):
    if not question.strip():
        st.warning("Please enter a question.")
    else:
        with st.spinner("Searching..."):
            try:
                response = requests.post(
                    f"{API_URL}/ask", json={"question": question}, timeout=60
                )
            except requests.RequestException as e:
                st.error(f"Could not reach the backend: {e}")
            else:
                if response.status_code == 200:
                    data = response.json()
                    st.write(data["answer"])
                    with st.expander("Sources"):
                        st.json(data["sources"])
                else:
                    st.error(response.json().get("detail", "Request failed"))
