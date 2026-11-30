import firebase_admin
import streamlit as st
from firebase_admin import credentials, firestore

@st.cache_resource
def get_db():
    if not firebase_admin._apps:
        cred = credentials.Certificate(dict(st.secrets["firebase_service_account"]))
        firebase_admin.initialize_app(cred)
    return firestore.client()

def get_user_role(uid):
    doc = get_db().collection("users").document(uid).get()
    if not doc.exists:
        return "user"
    return doc.to_dict().get("role", "user")
