-- A durable, tenant-scoped pairing and attempt identity. The message remains
-- the source of truth for the lifecycle state. No database lock spans an AI call.
ALTER TABLE conversations ADD CONSTRAINT conversations_scope_uq UNIQUE (workspace_id, id);
ALTER TABLE messages ADD CONSTRAINT messages_scope_uq UNIQUE (workspace_id, conversation_id, id);
ALTER TABLE index_configs ADD CONSTRAINT index_configs_scope_uq UNIQUE (workspace_id, id);

CREATE TABLE chat_turns (
  workspace_id         uuid NOT NULL,
  conversation_id      uuid NOT NULL,
  user_message_id      uuid PRIMARY KEY,
  assistant_message_id uuid NOT NULL UNIQUE,
  request_id           uuid NOT NULL UNIQUE,
  index_config_id      uuid NOT NULL,
  top_k                integer NOT NULL CHECK (top_k BETWEEN 1 AND 20),
  created_at           timestamptz NOT NULL DEFAULT clock_timestamp(),
  heartbeat_at         timestamptz NOT NULL DEFAULT clock_timestamp(),
  error_code           text CHECK (error_code ~ '^[a-z][a-z0-9_]{0,63}$'),
  final_metadata       jsonb CHECK (jsonb_typeof(final_metadata) = 'object'),
  CONSTRAINT chat_turns_distinct_messages_check CHECK (user_message_id <> assistant_message_id),
  CONSTRAINT chat_turns_terminal_metadata_check CHECK (error_code IS NULL OR final_metadata IS NULL),
  CONSTRAINT chat_turns_conversation_fk FOREIGN KEY (workspace_id, conversation_id)
    REFERENCES conversations (workspace_id, id) ON DELETE CASCADE,
  CONSTRAINT chat_turns_user_message_fk FOREIGN KEY (workspace_id, conversation_id, user_message_id)
    REFERENCES messages (workspace_id, conversation_id, id) ON DELETE CASCADE,
  CONSTRAINT chat_turns_assistant_message_fk FOREIGN KEY (workspace_id, conversation_id, assistant_message_id)
    REFERENCES messages (workspace_id, conversation_id, id) ON DELETE CASCADE,
  CONSTRAINT chat_turns_recipe_fk FOREIGN KEY (workspace_id, index_config_id)
    REFERENCES index_configs (workspace_id, id)
);
CREATE INDEX chat_turns_conversation_idx
  ON chat_turns (workspace_id, conversation_id, created_at DESC, user_message_id DESC);
ALTER TABLE chat_turns ENABLE ROW LEVEL SECURITY;
ALTER TABLE chat_turns FORCE ROW LEVEL SECURITY;
CREATE POLICY tenant_isolation ON chat_turns
  USING (workspace_id = NULLIF(current_setting('app.workspace_id', true), '')::uuid)
  WITH CHECK (workspace_id = NULLIF(current_setting('app.workspace_id', true), '')::uuid);
