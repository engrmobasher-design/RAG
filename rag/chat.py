def sessions(client):
    return client.table("chat_sessions").select("id,title,created_at").order("created_at", desc=True).execute().data


def create_session(client, user_id):
    return client.table("chat_sessions").insert({"user_id": user_id, "title": "New conversation"}).execute().data[0]


def messages(client, session_id):
    return client.table("chat_messages").select("id,role,content,sources,created_at").eq("session_id", session_id).order("created_at").execute().data


def save(client, user_id, session_id, role, content, sources=None):
    return client.table("chat_messages").insert({"user_id": user_id, "session_id": session_id,
        "role": role, "content": content, "sources": sources or []}).execute()


def title_from_question(client, session_id, question):
    client.table("chat_sessions").update({"title": question.strip()[:70]}).eq("id", session_id).eq("title", "New conversation").execute()


def delete_session(client, session_id):
    client.table("chat_sessions").delete().eq("id", session_id).execute()
