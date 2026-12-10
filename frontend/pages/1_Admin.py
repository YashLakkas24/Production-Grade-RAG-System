import requests
import streamlit as st

API_URL = "http://127.0.0.1:8000"

st.title("Admin: Document Management")

api_key = st.text_input("Admin API key", type="password")

if not api_key:
    st.info("Enter the admin API key to manage documents.")
    st.stop()

headers = {"X-API-Key": api_key}

uploaded_files = st.file_uploader(
    "Upload PDF", type=["pdf"], accept_multiple_files=True
)

if uploaded_files and st.button("Process PDFs"):
    files = {
        (
            "files",
            (uploaded_file.name, uploaded_file.getvalue(), "application/pdf"),
        )
        for uploaded_file in uploaded_files
    }
    with st.spinner(f"Processing {len(uploaded_files)} documents..."):
        try:

            response = requests.post(
                f"{API_URL}/admin/documents",
                files=files,
                headers=headers,
                timeout=600,
            )

            if response.status_code == 200:
                data = response.json()

                st.success(
                    f"Processed {data['successful']} of {data['total']} documents."
                )

                for result in data["results"]:
                    if result["status"] == "success":
                        st.success(
                            f"{result['filename']}: "
                            f"{result['chunks']} chunks stored"
                        )
                    else:
                        st.error(f"{result['filename']}: {result['error']}")

                # st.rerun()

            else:
                st.error(response.json().get("detail", "Upload failed"))

        except requests.RequestException as e:
            st.error(f"Could not reach the backend: {e}")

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
