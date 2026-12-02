-- content.db version 2 (docs/adr/0004): an approval is bound to the content it approved.
-- approved_sha256 is the SHA-256 of the fact's canonical content (contracts/fact.py,
-- content_sha256), stored when a human approves; '' for every fact not approved through it.
-- Precious data: applied only by migrate_db --apply (docs/adr/0006).

ALTER TABLE facts ADD COLUMN approved_sha256 TEXT NOT NULL DEFAULT '';
ALTER TABLE facts_history ADD COLUMN approved_sha256 TEXT NOT NULL DEFAULT '';
