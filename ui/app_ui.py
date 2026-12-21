import os
import requests
import streamlit as st

API = os.getenv("API_URL", "http://localhost:8000")
st.title("Churn prediction")

spec = requests.get(f"{API}/openapi.json", timeout=10).json()
path, op = next((p, m["post"]) for p, m in spec["paths"].items() if "post" in m)
schema = op["requestBody"]["content"]["application/json"]["schema"]
if "$ref" in schema:
    schema = spec["components"]["schemas"][schema["$ref"].split("/")[-1]]

with st.form("client"):
    data = {}
    cols = st.columns(2)
    for i, (name, f) in enumerate(schema["properties"].items()):
        box, kind = cols[i % 2], f.get("type")
        if "enum" in f:
            data[name] = box.selectbox(name, f["enum"])
        elif kind == "integer":
            data[name] = box.number_input(name, value=0, step=1)
        elif kind == "number":
            data[name] = box.number_input(name, value=0.0)
        elif kind == "boolean":
            data[name] = box.checkbox(name)
        else:
            data[name] = box.text_input(name)
    send = st.form_submit_button("Predict")

if send:
    r = requests.post(f"{API}{path}", json=data, timeout=10)
    if r.ok:
        st.success(r.json())
    else:
        st.error(r.text)