"""PostgreSQL connection pool and the schema every store shares.

Each `connect()` block is one transaction: it commits when the block ends and rolls back
if it raises. Rows come back as dicts.
"""

from collections.abc import Iterator
from contextlib import contextmanager

import psycopg
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

# Tables are created in order, since later ones reference earlier ones. Times are Unix
# seconds. New features add tables instead of changing old ones, so no migrations yet.
SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    email TEXT NOT NULL UNIQUE,
    password_hash TEXT NOT NULL
);
ALTER TABLE users ADD COLUMN IF NOT EXISTS name TEXT;
ALTER TABLE users ADD COLUMN IF NOT EXISTS phone_number TEXT;
CREATE TABLE IF NOT EXISTS sessions (
    token_digest BYTEA PRIMARY KEY,
    user_id BIGINT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    expires_at BIGINT NOT NULL
);
CREATE INDEX IF NOT EXISTS sessions_expiry ON sessions(expires_at);
CREATE TABLE IF NOT EXISTS refresh_tokens (
    token_digest BYTEA PRIMARY KEY,
    access_digest BYTEA NOT NULL UNIQUE REFERENCES sessions(token_digest) ON DELETE CASCADE,
    expires_at BIGINT NOT NULL
);

CREATE TABLE IF NOT EXISTS moves (
    id TEXT PRIMARY KEY,
    -- Creation order, to sort moves made in the same second.
    seq BIGINT GENERATED ALWAYS AS IDENTITY,
    user_id BIGINT REFERENCES users(id) ON DELETE CASCADE,
    guest_digest BYTEA UNIQUE,
    created_at BIGINT NOT NULL,
    last_used_at BIGINT NOT NULL,
    CHECK ((user_id IS NULL) <> (guest_digest IS NULL))
);
CREATE INDEX IF NOT EXISTS moves_user ON moves(user_id);
-- Small one-room moves: one room video per move.
CREATE TABLE IF NOT EXISTS move_videos (
    id TEXT PRIMARY KEY,
    move_id TEXT NOT NULL UNIQUE REFERENCES moves(id) ON DELETE CASCADE,
    filename TEXT NOT NULL,
    content_type TEXT NOT NULL,
    size_bytes BIGINT NOT NULL,
    storage_path TEXT NOT NULL,
    created_at BIGINT NOT NULL
);
-- Keep the post-move recording separate from the room video used for the initial inventory.
CREATE TABLE IF NOT EXISTS move_after_videos (
    id TEXT PRIMARY KEY,
    move_id TEXT NOT NULL UNIQUE REFERENCES moves(id) ON DELETE CASCADE,
    filename TEXT NOT NULL,
    content_type TEXT NOT NULL,
    size_bytes BIGINT NOT NULL,
    storage_path TEXT NOT NULL,
    created_at BIGINT NOT NULL
);
-- SC-06: origin and destination are kept apart, since one end can have stairs and the
-- other an elevator.
CREATE TABLE IF NOT EXISTS move_places (
    move_id TEXT NOT NULL REFERENCES moves(id) ON DELETE CASCADE,
    role TEXT NOT NULL CHECK (role IN ('origin', 'destination')),
    road_address TEXT NOT NULL,
    detail_address TEXT,
    floor INTEGER,
    elevator TEXT NOT NULL,
    elevator_source TEXT,
    updated_at BIGINT NOT NULL,
    PRIMARY KEY (move_id, role)
);
-- The user's ladder truck choice (use / not_use); null means the default applies.
ALTER TABLE move_places ADD COLUMN IF NOT EXISTS ladder TEXT
    CHECK (ladder IN ('use', 'not_use'));
CREATE TABLE IF NOT EXISTS move_building_lookups (
    move_id TEXT NOT NULL REFERENCES moves(id) ON DELETE CASCADE,
    role TEXT NOT NULL CHECK (role IN ('origin', 'destination')),
    status TEXT NOT NULL,
    adm_cd TEXT,
    mountain BOOLEAN NOT NULL DEFAULT FALSE,
    lot_main INTEGER,
    lot_sub INTEGER,
    rows_json TEXT,
    building_json TEXT,
    checked_at BIGINT,
    PRIMARY KEY (move_id, role)
);
CREATE TABLE IF NOT EXISTS move_routes (
    move_id TEXT PRIMARY KEY REFERENCES moves(id) ON DELETE CASCADE,
    status TEXT NOT NULL,
    origin_address TEXT NOT NULL,
    destination_address TEXT NOT NULL,
    distance_m INTEGER,
    duration_s INTEGER,
    origin_x DOUBLE PRECISION,
    origin_y DOUBLE PRECISION,
    destination_x DOUBLE PRECISION,
    destination_y DOUBLE PRECISION,
    checked_at BIGINT
);
CREATE TABLE IF NOT EXISTS move_date_info (
    move_id TEXT PRIMARY KEY REFERENCES moves(id) ON DELETE CASCADE,
    move_date TEXT NOT NULL,
    holiday_status TEXT NOT NULL,
    lunar_status TEXT NOT NULL,
    info_json TEXT NOT NULL,
    checked_at BIGINT NOT NULL
);
-- Shared by every move: 'holidays:2026', 'lunar:2026-11'.
CREATE TABLE IF NOT EXISTS calendar_cache (
    key TEXT PRIMARY KEY,
    status TEXT NOT NULL,
    data_json TEXT NOT NULL,
    fetched_at BIGINT NOT NULL
);
CREATE TABLE IF NOT EXISTS move_schedules (
    move_id TEXT PRIMARY KEY REFERENCES moves(id) ON DELETE CASCADE,
    move_date TEXT NOT NULL,
    start_time TEXT NOT NULL,
    updated_at BIGINT NOT NULL
);
CREATE TABLE IF NOT EXISTS move_review_details (
    move_id TEXT PRIMARY KEY REFERENCES moves(id) ON DELETE CASCADE,
    delivery_date TEXT,
    notes TEXT
);

CREATE TABLE IF NOT EXISTS move_analyses (
    analysis_id TEXT PRIMARY KEY,
    -- Creation order, to pick the newest of jobs started in the same second.
    seq BIGINT GENERATED ALWAYS AS IDENTITY,
    move_id TEXT NOT NULL REFERENCES moves(id) ON DELETE CASCADE,
    media_id TEXT NOT NULL,
    status TEXT NOT NULL,
    progress DOUBLE PRECISION NOT NULL DEFAULT 0,
    demo BOOLEAN NOT NULL DEFAULT FALSE,
    demo_fail BOOLEAN NOT NULL DEFAULT FALSE,
    result_json TEXT,
    error_json TEXT,
    created_at BIGINT NOT NULL,
    updated_at BIGINT NOT NULL
);
CREATE INDEX IF NOT EXISTS move_analyses_move ON move_analyses(move_id);
CREATE INDEX IF NOT EXISTS move_analyses_queue ON move_analyses(status, created_at);
CREATE TABLE IF NOT EXISTS move_inventories (
    analysis_id TEXT PRIMARY KEY REFERENCES move_analyses(analysis_id) ON DELETE CASCADE,
    items JSONB NOT NULL,
    confirmed BOOLEAN NOT NULL DEFAULT FALSE
);
CREATE TABLE IF NOT EXISTS move_chat_proposals (
    move_id TEXT PRIMARY KEY REFERENCES moves(id) ON DELETE CASCADE,
    proposal_id TEXT NOT NULL,
    snapshot TEXT NOT NULL,
    changes JSONB NOT NULL,
    applied BOOLEAN NOT NULL DEFAULT FALSE
);
-- SC-14~16: the after-move video compared with the confirmed list of one analysis.
CREATE TABLE IF NOT EXISTS move_comparisons (
    comparison_id TEXT PRIMARY KEY,
    -- Creation order, to pick the newest of comparisons started in the same second.
    seq BIGINT GENERATED ALWAYS AS IDENTITY,
    move_id TEXT NOT NULL REFERENCES moves(id) ON DELETE CASCADE,
    analysis_id TEXT NOT NULL REFERENCES move_analyses(analysis_id) ON DELETE CASCADE,
    before_media_id TEXT NOT NULL,
    after_media_id TEXT NOT NULL,
    -- The confirmed list as it was when the comparison started.
    inventory JSONB NOT NULL,
    status TEXT NOT NULL,
    progress DOUBLE PRECISION NOT NULL DEFAULT 0,
    demo BOOLEAN NOT NULL DEFAULT FALSE,
    demo_fail BOOLEAN NOT NULL DEFAULT FALSE,
    result_json TEXT,
    error_json TEXT,
    -- item_id -> confirmed / not_found, the user's answers for items needing a check.
    checks JSONB NOT NULL DEFAULT '{}'::jsonb,
    reviewed_at BIGINT,
    created_at BIGINT NOT NULL,
    updated_at BIGINT NOT NULL
);
CREATE INDEX IF NOT EXISTS move_comparisons_move ON move_comparisons(move_id);
CREATE INDEX IF NOT EXISTS move_comparisons_queue ON move_comparisons(status, created_at);
-- SC-11: moving companies, requests for their offers, and the offers they send.
CREATE TABLE IF NOT EXISTS vendors (
    vendor_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    representative TEXT,
    business_number TEXT,
    phone TEXT,
    address TEXT,
    active BOOLEAN NOT NULL DEFAULT TRUE,
    -- Sample vendors of the demo mode, never real companies.
    demo BOOLEAN NOT NULL DEFAULT FALSE,
    created_at BIGINT NOT NULL,
    updated_at BIGINT NOT NULL
);
CREATE TABLE IF NOT EXISTS offer_requests (
    request_id TEXT PRIMARY KEY,
    seq BIGINT GENERATED ALWAYS AS IDENTITY,
    move_id TEXT NOT NULL REFERENCES moves(id) ON DELETE CASCADE,
    -- The confirmed list and move conditions vendors are asked to quote for.
    snapshot JSONB NOT NULL,
    snapshot_hash TEXT NOT NULL,
    idempotency_key TEXT,
    closed BOOLEAN NOT NULL DEFAULT FALSE,
    demo BOOLEAN NOT NULL DEFAULT FALSE,
    created_at BIGINT NOT NULL,
    expires_at BIGINT NOT NULL,
    UNIQUE (move_id, idempotency_key)
);
CREATE INDEX IF NOT EXISTS offer_requests_move ON offer_requests(move_id);
-- Every change to an offer is a new version; earlier versions are kept as sent.
CREATE TABLE IF NOT EXISTS vendor_offers (
    offer_id TEXT NOT NULL,
    version INTEGER NOT NULL,
    request_id TEXT NOT NULL REFERENCES offer_requests(request_id) ON DELETE CASCADE,
    vendor_id TEXT NOT NULL REFERENCES vendors(vendor_id),
    status TEXT NOT NULL,
    terms JSONB NOT NULL,
    created_at BIGINT NOT NULL,
    PRIMARY KEY (offer_id, version)
);
CREATE INDEX IF NOT EXISTS vendor_offers_request ON vendor_offers(request_id);
-- Contract drafts are never edited in place: a change is a new version of the same draft.
CREATE TABLE IF NOT EXISTS contract_drafts (
    draft_id TEXT NOT NULL,
    version INTEGER NOT NULL,
    move_id TEXT NOT NULL REFERENCES moves(id) ON DELETE CASCADE,
    offer_id TEXT NOT NULL,
    offer_version INTEGER NOT NULL,
    content JSONB NOT NULL,
    status TEXT NOT NULL DEFAULT 'draft',
    created_at BIGINT NOT NULL,
    PRIMARY KEY (draft_id, version),
    FOREIGN KEY (offer_id, offer_version) REFERENCES vendor_offers(offer_id, version)
);
CREATE INDEX IF NOT EXISTS contract_drafts_move ON contract_drafts(move_id);
-- The vendor the user actually moved with: one draft per move, fixed once chosen.
CREATE TABLE IF NOT EXISTS move_final_drafts (
    move_id TEXT PRIMARY KEY REFERENCES moves(id) ON DELETE CASCADE,
    draft_id TEXT NOT NULL,
    finalized_at BIGINT NOT NULL
);
-- Include successful analyses saved before editable inventories existed.
INSERT INTO move_inventories (analysis_id, items)
SELECT a.analysis_id, a.result_json::jsonb -> 'items' FROM move_analyses a
WHERE a.status = 'completed'
AND NOT EXISTS (SELECT 1 FROM move_inventories i WHERE i.analysis_id = a.analysis_id)
ON CONFLICT DO NOTHING;
"""


class Database:
    def __init__(self, url: str, max_size: int = 10):
        self.pool = ConnectionPool(
            url, min_size=1, max_size=max_size, open=False,
            kwargs={"row_factory": dict_row},
        )

    def open(self) -> None:
        self.pool.open(wait=True)

    def close(self) -> None:
        self.pool.close()

    @contextmanager
    def connect(self) -> Iterator[psycopg.Connection]:
        with self.pool.connection() as db:
            yield db

    def initialize(self) -> None:
        with self.connect() as db:
            # Several API processes starting at once must not create tables twice.
            db.execute("SELECT pg_advisory_xact_lock(4247)")
            db.execute(SCHEMA)
