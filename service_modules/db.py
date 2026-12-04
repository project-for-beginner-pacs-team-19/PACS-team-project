import firebase_admin
import streamlit as st
from firebase_admin import credentials, firestore


@st.cache_resource
def init_firebase():
    """Firebase Admin SDK를 한 번만 초기화한다. Auth와 Firestore가 이 초기화를 같이 쓴다."""
    if not firebase_admin._apps:
        cred = credentials.Certificate(dict(st.secrets["firebase_service_account"]))
        firebase_admin.initialize_app(cred)
    return firebase_admin.get_app()


def get_db():
    """Firestore 클라이언트를 반환한다."""
    init_firebase()
    return firestore.client()


def get_user(uid):
    """users/{uid} 문서를 dict로 반환한다. 문서가 없으면 None."""
    doc = get_db().collection("users").document(uid).get()
    if not doc.exists:
        return None
    return {"uid": doc.id, **(doc.to_dict() or {})}

def get_patient(uid):
    doc = get_db().collection("patients").document(uid).get()
    if not doc.exists:
        return None
    return {"uid": doc.id, **(doc.to_dict() or {})}

def get_studies(uid):
    doc = get_db().collection("studies").document(uid).get()
    if not doc.exists:
        return None
    return {"uid": doc.id, **(doc.to_dict() or {})}

def get_series(uid):
    doc = get_db().collection("series").document(uid).get()
    if not doc.exists:
        return None
    return {"uid": doc.id, **(doc.to_dict() or {})}