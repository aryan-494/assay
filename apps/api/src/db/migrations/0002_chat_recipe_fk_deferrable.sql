-- A workspace purge cascades through index_configs and, indirectly, through
-- conversations/messages into chat_turns. Check the recipe reference at commit,
-- after both cascade paths have completed. Standalone recipe deletion still
-- fails if a turn references it; cross-tenant references still cannot commit.
ALTER TABLE chat_turns
  ALTER CONSTRAINT chat_turns_recipe_fk DEFERRABLE INITIALLY DEFERRED;
