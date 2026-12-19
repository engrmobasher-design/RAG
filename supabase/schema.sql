-- Run in Supabase SQL Editor as the project database owner.
create extension if not exists vector with schema extensions;
create extension if not exists pgcrypto with schema extensions;

create table if not exists public.profiles (
 id uuid primary key references auth.users(id) on delete cascade,
 email text not null,
 created_at timestamptz not null default now()
);
create table if not exists public.documents (
 id uuid primary key default gen_random_uuid(),
 user_id uuid not null references auth.users(id) on delete cascade default auth.uid(),
 filename text not null,
 content_hash text not null,
 chunk_count integer not null default 0 check (chunk_count >= 0),
 status text not null default 'processing' check (status in ('processing','ready','failed')),
 created_at timestamptz not null default now(),
 unique(user_id, content_hash), unique(id, user_id)
);
create table if not exists public.document_chunks (
 id uuid primary key default gen_random_uuid(),
 user_id uuid not null references auth.users(id) on delete cascade default auth.uid(),
 document_id uuid not null,
 filename text not null,
 page_number integer,
 chunk_index integer not null check (chunk_index > 0),
 content text not null,
 embedding extensions.vector(384) not null,
 created_at timestamptz not null default now(),
 foreign key(document_id, user_id) references public.documents(id, user_id) on delete cascade,
 unique(document_id, chunk_index)
);
create table if not exists public.chat_sessions (
 id uuid primary key default gen_random_uuid(),
 user_id uuid not null references auth.users(id) on delete cascade default auth.uid(),
 title text not null default 'New conversation',
 created_at timestamptz not null default now(),
 unique(id, user_id)
);
create table if not exists public.chat_messages (
 id uuid primary key default gen_random_uuid(),
 user_id uuid not null references auth.users(id) on delete cascade default auth.uid(),
 session_id uuid not null,
 role text not null check (role in ('user','assistant')),
 content text not null,
 sources jsonb not null default '[]'::jsonb,
 created_at timestamptz not null default now(),
 foreign key(session_id, user_id) references public.chat_sessions(id, user_id) on delete cascade
);

create index if not exists idx_docs_user on public.documents(user_id, created_at desc);
create index if not exists idx_chunks_user on public.document_chunks(user_id);
create index if not exists idx_chunks_doc on public.document_chunks(document_id);
create index if not exists idx_sessions_user on public.chat_sessions(user_id, created_at desc);
create index if not exists idx_messages_session on public.chat_messages(session_id, created_at);
-- HNSW cosine index; test recall and planner choice for your workload.
create index if not exists idx_chunks_embedding on public.document_chunks
 using hnsw (embedding extensions.vector_cosine_ops);

alter table public.profiles enable row level security;
alter table public.documents enable row level security;
alter table public.document_chunks enable row level security;
alter table public.chat_sessions enable row level security;
alter table public.chat_messages enable row level security;

create policy "profile own select" on public.profiles for select to authenticated using (id = (select auth.uid()));
create policy "profile own insert" on public.profiles for insert to authenticated with check (id = (select auth.uid()));
create policy "profile own update" on public.profiles for update to authenticated using (id = (select auth.uid())) with check (id = (select auth.uid()));
create policy "documents own all" on public.documents for all to authenticated using (user_id = (select auth.uid())) with check (user_id = (select auth.uid()));
create policy "chunks own all" on public.document_chunks for all to authenticated using (user_id = (select auth.uid())) with check (user_id = (select auth.uid()));
create policy "sessions own all" on public.chat_sessions for all to authenticated using (user_id = (select auth.uid())) with check (user_id = (select auth.uid()));
create policy "messages own all" on public.chat_messages for all to authenticated using (user_id = (select auth.uid())) with check (user_id = (select auth.uid()));

-- Profile creation after email signup; trigger runs with elevated privileges.
create or replace function public.handle_new_user() returns trigger
 language plpgsql security definer set search_path = '' as $$
begin
 insert into public.profiles(id, email) values(new.id, coalesce(new.email,''))
 on conflict (id) do update set email = excluded.email;
 return new;
end; $$;
revoke all on function public.handle_new_user() from public, anon, authenticated;
drop trigger if exists on_auth_user_created on auth.users;
create trigger on_auth_user_created after insert on auth.users
 for each row execute function public.handle_new_user();
insert into public.profiles(id,email) select id, coalesce(email,'') from auth.users
on conflict(id) do nothing;

-- Invoker permissions retain RLS. No user_id argument: tenant identity comes from JWT.
create or replace function public.match_document_chunks(
 query_embedding extensions.vector(384), match_threshold float default 0.35,
 match_count int default 5
) returns table (
 id uuid, document_id uuid, filename text, page_number integer,
 chunk_index integer, content text, similarity float
) language sql stable security invoker set search_path = '' as $$
 select c.id, c.document_id, c.filename, c.page_number, c.chunk_index, c.content,
        (1 - (c.embedding <=> query_embedding))::float as similarity
 from public.document_chunks c
 join public.documents d on d.id = c.document_id and d.user_id = c.user_id
 where c.user_id = (select auth.uid()) and d.status = 'ready'
   and 1 - (c.embedding <=> query_embedding) >= greatest(0.0, least(1.0, match_threshold))
 order by c.embedding <=> query_embedding
 limit least(greatest(match_count, 1), 20);
$$;
revoke all on function public.match_document_chunks(extensions.vector, float, int) from public, anon;
grant execute on function public.match_document_chunks(extensions.vector, float, int) to authenticated;
grant usage on schema public to authenticated;
grant select, insert, update, delete on public.profiles, public.documents, public.document_chunks,
 public.chat_sessions, public.chat_messages to authenticated;
