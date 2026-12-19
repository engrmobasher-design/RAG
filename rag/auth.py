import streamlit as st
from rag.db import new_client, authenticated_client


def login(email, password):
    client = new_client()
    result = client.auth.sign_in_with_password({"email": email.strip(), "password": password})
    if not result.session:
        raise ValueError("Please confirm your email before logging in.")
    store_session(result.session)


def register(email, password):
    return new_client().auth.sign_up({"email": email.strip(), "password": password})


def store_session(session):
    st.session_state["tokens"] = (session.access_token, session.refresh_token)


def current():
    tokens = st.session_state.get("tokens")
    if not tokens:
        return None, None
    try:
        client, result = authenticated_client(*tokens)
        store_session(result.session)
        return client, result.user
    except Exception:
        st.session_state.pop("tokens", None)
        return None, None


def logout(client):
    try:
        client.auth.sign_out()
    finally:
        st.session_state.clear()
