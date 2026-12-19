from supabase import create_client
from rag.config import required


def new_client():
    config = required()
    # Publishable/anon key only. No service-role client is ever constructed.
    return create_client(config["SUPABASE_URL"], config["SUPABASE_KEY"])


def authenticated_client(access_token, refresh_token):
    client = new_client()
    response = client.auth.set_session(access_token, refresh_token)
    if not response.session or not response.user:
        raise ValueError("Session expired. Please log in again.")
    return client, response
