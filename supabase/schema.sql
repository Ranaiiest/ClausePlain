
create extension if not exists vector;

create table if not exists clauseplain_documents (
  tenant_id text not null default 'default',
  contract_id text not null,
  content text not null default '',
  meta jsonb not null default '{}'::jsonb,
  updated_at timestamptz not null default now(),
  primary key (tenant_id, contract_id)
);

create table if not exists clauseplain_chunks (
  chunk_id text primary key,
  tenant_id text not null default 'default',
  contract_id text not null,
  chunk_index integer not null,
  content text not null,
  embedding vector not null,
  created_at timestamptz not null default now()
);

create index if not exists idx_clauseplain_chunks_tenant_contract
  on clauseplain_chunks (tenant_id, contract_id);

create or replace function match_document_chunks(
  query_embedding vector,
  match_count integer default 5,
  filter_contract_id text default null,
  filter_tenant_id text default null
)
returns table (
  chunk_id text,
  contract_id text,
  tenant_id text,
  chunk_index integer,
  content text,
  score double precision
)
language sql
stable
as $$
  select
    c.chunk_id,
    c.contract_id,
    c.tenant_id,
    c.chunk_index,
    c.content,
    1 - (c.embedding <=> query_embedding) as score
  from clauseplain_chunks c
  where (filter_contract_id is null or c.contract_id = filter_contract_id)
    and (filter_tenant_id is null or c.tenant_id = filter_tenant_id)
    and vector_dims(c.embedding) = vector_dims(query_embedding)
  order by c.embedding <=> query_embedding
  limit greatest(match_count, 1);
$$;

create or replace function cleanup_expired_clauseplain(ttl_hours integer default 24)
returns void
language sql
as $$
  delete from clauseplain_chunks
  where created_at < now() - make_interval(hours => greatest(ttl_hours, 1));

  delete from clauseplain_documents
  where updated_at < now() - make_interval(hours => greatest(ttl_hours, 1));
$$;
