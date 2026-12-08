import requests
import streamlit as st

API_URL = "http://127.0.0.1:8000"

st.title("Admin: Document Management")

api_key = st.text_input("Admin API key", type="password")

if not api_key:
    st.info("Enter the admin API key to manage documents.")
    st.stop()

headers = {"X-API-Key": api_key}

uploaded_file = st.file_uploader("Upload PDF", type=["pdf"])

if uploaded_file and st.button("Process PDF"):
    files = {"file": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf")}
    with st.spinner("Processing PDF..."):
        try:
            response = requests.post(
                f"{API_URL}/admin/documents", files=files, headers=headers, timeout=300
            )
        except requests.RequestException as e:
            st.error(f"Could not reach the backend: {e}")
        else:
            if response.status_code == 200:
                st.success("Uploaded successfully")
                st.json(response.json())
            else:
                st.error(response.json().get("detail", "Upload failed"))

st.subheader("Documents")

try:
    response = requests.get(f"{API_URL}/admin/documents", headers=headers, timeout=10)
except requests.RequestException as e:
    st.error(f"Could not reach the backend: {e}")
    st.stop()

if response.status_code != 200:
    st.error(response.json().get("detail", "Could not load documents"))
    st.stop()

for doc in response.json():
    col1, col2 = st.columns([4, 1])
    col1.write(f"**{doc['filename']}**: {doc['status']}, {doc['chunks']} chunks")
    if col2.button("Delete", key=f"delete-{doc['id']}"):
        result = requests.delete(
            f"{API_URL}/admin/documents/{doc['id']}", headers=headers, timeout=30
        )
        if result.status_code == 200:
            st.rerun()
        else:
            st.error(result.json().get("detail", "Delete failed"))
