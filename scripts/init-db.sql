-- The official PostgreSQL entrypoint runs this only when initializing an empty volume.
-- Application tables and indexes will be introduced through migrations later.
CREATE EXTENSION IF NOT EXISTS vector;
