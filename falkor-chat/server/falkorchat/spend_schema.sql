-- The spending record's contract (docs/plans/cyber-storefront.md §3.9, FR-19): one SQLite
-- file, default ~/.local/state/graphmind-ai-lab/spend.sqlite3 (FALKORCHAT_SPEND_DB).
--
-- Only falkorchat/spend.py writes it. Every reader (presenter route, shop_spend.sh, the live
-- scripts, the dashboard) checks `PRAGMA user_version` first and reads the views `spend`,
-- `unknown_calls` and `notices`, never the tables.
--
-- Units: money in whole billionths of a US dollar, times in whole UTC milliseconds.
-- Journal: SQLite's rollback journal, never WAL, so a read-only connection can read it.
-- No text of a conversation, no address and no credential is stored.

-- Raised only when an existing reader would break.
PRAGMA user_version = 1;

-- One row per model call to an address outside this machine and its private networks.
-- Written before the call ('open'), completed after it.
CREATE TABLE IF NOT EXISTS calls (
    id            TEXT PRIMARY KEY,   -- made by the caller, so a late write cannot count twice
    component     TEXT NOT NULL,      -- 'shop'
    model         TEXT NOT NULL,      -- '<provider>/<model-id>'
    status        TEXT NOT NULL CHECK (status IN ('open', 'known', 'free', 'unknown')),
    input_tokens  INTEGER,
    output_tokens INTEGER,
    cost          INTEGER CHECK (cost >= 0),
    started_at    INTEGER NOT NULL,
    overdue_at    INTEGER NOT NULL,   -- row written + 10 minutes: an open row is unknown from here
    finished_at   INTEGER,
    unknown_at    INTEGER,            -- when it became unknown; kept if it is completed later
    dismissed_at  INTEGER,            -- when the owner dismissed it as an unknown call
    CHECK ((status = 'known') = (cost IS NOT NULL)),
    CHECK ((status = 'open') = (finished_at IS NULL)),
    CHECK (status <> 'unknown' OR unknown_at IS NOT NULL)
);

-- One row per warning step reached. The step is the key: no process or restart repeats one.
CREATE TABLE IF NOT EXISTS warnings (
    step         INTEGER PRIMARY KEY CHECK (step > 0),  -- 10000000000 = US$10
    total        INTEGER NOT NULL,                      -- the total when it was reached
    at           INTEGER NOT NULL,
    dismissed_at INTEGER
);

-- SQLite's own clock, in milliseconds.
CREATE VIEW IF NOT EXISTS clock AS
SELECT CAST(strftime('%s', 'now') AS INTEGER) * 1000
     + CAST(substr(strftime('%f', 'now'), 4) AS INTEGER) AS now;

-- THE definition of a call of unknown cost, dismissed ones included:
--   finished without a cost and not free; or
--   open and overdue; or
--   open and dated more than 10 minutes in the future (the clock was set back).
-- `unknown_at` is stored once a writer has seen the row; until then it is derived here.
CREATE VIEW IF NOT EXISTS unknown_calls AS
SELECT c.id,
       COALESCE(c.unknown_at,
                CASE WHEN c.overdue_at <= clock.now THEN c.overdue_at ELSE c.started_at END
       ) AS unknown_at,
       c.dismissed_at
  FROM calls AS c, clock
 WHERE c.status = 'unknown'
    OR (c.status = 'open'
        AND (c.unknown_at IS NOT NULL
             OR c.overdue_at <= clock.now
             OR c.started_at > clock.now + 600000));

-- THE definition of the total. One row.
CREATE VIEW IF NOT EXISTS spend AS
SELECT COALESCE(SUM(cost), 0)               AS total,         -- known costs only
       COUNT(*)                             AS calls,         -- every call, whatever its status
       (SELECT COUNT(*) FROM unknown_calls) AS unknown_calls, -- dismissed ones included
       MAX(cost)                            AS highest_cost   -- of one call; NULL if none is known
  FROM calls;

-- THE definition of an open notice: one per undismissed step, plus one shared by all
-- undismissed unknown calls. `id` is what a dismissal takes ('10', '2.5', 'unknown:<at>').
CREATE VIEW IF NOT EXISTS notices AS
SELECT CASE WHEN step % 1000000000 = 0
            THEN CAST(step / 1000000000 AS TEXT)
            ELSE rtrim(printf('%d.%09d', step / 1000000000, step % 1000000000), '0')
       END   AS id,
       total AS total,  -- a step: the total when it was reached; unknown: the total now
       at    AS at,
       NULL  AS calls   -- a step: NULL; unknown: the number of undismissed unknown calls
  FROM warnings
 WHERE dismissed_at IS NULL
UNION ALL
SELECT 'unknown:' || MAX(unknown_at), (SELECT total FROM spend), MAX(unknown_at), COUNT(*)
  FROM unknown_calls
 WHERE dismissed_at IS NULL
HAVING COUNT(*) > 0;
