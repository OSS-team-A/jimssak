"""SC-11 offer requests and vendor offers.

A request freezes the confirmed list and the move conditions (the snapshot) that vendors quote
for. Offers are versioned: a vendor changing an offer adds a version, earlier ones stay as
sent. When the list or the conditions change later, offers made for the old snapshot are
marked stale.

Demo mode (OFFERS_DEMO=true): three sample vendors, marked demo, answer each request a few
seconds after it is made. Their offers are worked out from the request's own snapshot.
"""

import hashlib
import json
import secrets
import time
from datetime import date, datetime, timedelta

from psycopg import Connection
from psycopg.types.json import Jsonb

from ..db import Database
from ..schemas.moves import KST
from .analysis import AnalysisStore
from .inventory import load_inventory
from .moves import MoveStore, place_ladder

DEMO_VENDORS = (
    ("vnd_demo_a", "A업체"),
    ("vnd_demo_b", "B업체"),
    ("vnd_demo_c", "C업체"),
)
ITEM_FIELDS = ("item_id", "label_ko", "quantity", "dimensions_cm", "notes",
               "disassembly_required", "disassembly_possible")


class OfferNotAllowed(Exception):
    """The request is closed or expired, or the vendor is inactive."""


def today_kst() -> date:
    return datetime.now(KST).date()


def move_snapshot(
    moves: MoveStore, analyses: AnalysisStore, move_id: str,
) -> dict | None:
    """The confirmed list and move conditions as vendors see them; None if not confirmed."""
    job = analyses.current(move_id)
    inventory = load_inventory(analyses.db, job)
    if job is None or inventory.status != "confirmed":
        return None
    places, schedule = moves.get_details(move_id)
    lookups = moves.get_lookups(move_id)
    review = moves.get_review(move_id)

    def place(role: str) -> dict | None:
        record = places.get(role)
        if record is None:
            return None
        ladder, _ = place_ladder(record, lookups.get(role))
        return {"road_address": record.road_address, "detail_address": record.detail_address,
                "floor": record.floor, "elevator": record.elevator, "ladder": ladder}

    return {
        "analysis_id": job.analysis_id,
        "items": [
            {key: value for key, value in item.model_dump(mode="json").items()
             if key in ITEM_FIELDS}
            for item in inventory.items
        ],
        "origin": place("origin"),
        "destination": place("destination"),
        "schedule": ({"move_date": schedule.move_date, "start_time": schedule.start_time}
                     if schedule else None),
        "delivery_date": (review.delivery_date.isoformat()
                          if review and review.delivery_date else None),
    }


def snapshot_version(snapshot: dict) -> str:
    canonical = json.dumps(snapshot, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canonical.encode()).hexdigest()[:16]


class OfferStore:
    def __init__(self, db: Database, request_hours: int, demo_seconds: float):
        self.db = db
        self.request_seconds = request_hours * 3600
        self.demo_seconds = demo_seconds
        # Replaceable so tests can move time forward.
        self.clock = time.time

    # --- vendors ---

    def ensure_demo_vendors(self) -> None:
        now = int(self.clock())
        with self.db.connect() as db:
            for vendor_id, name in DEMO_VENDORS:
                db.execute(
                    "INSERT INTO vendors(vendor_id, name, demo, created_at, updated_at) "
                    "VALUES (%s, %s, TRUE, %s, %s) ON CONFLICT (vendor_id) DO NOTHING",
                    (vendor_id, name, now, now),
                )

    def add_vendor(self, fields: dict) -> dict:
        now = int(self.clock())
        with self.db.connect() as db:
            return db.execute(
                "INSERT INTO vendors(vendor_id, name, representative, business_number, phone, "
                "address, created_at, updated_at) VALUES (%s, %s, %s, %s, %s, %s, %s, %s) "
                "RETURNING *",
                (f"vnd_{secrets.token_hex(8)}", fields["name"], fields.get("representative"),
                 fields.get("business_number"), fields.get("phone"), fields.get("address"),
                 now, now),
            ).fetchone()

    def vendors(self) -> list[dict]:
        with self.db.connect() as db:
            return db.execute("SELECT * FROM vendors ORDER BY created_at, vendor_id").fetchall()

    def vendor(self, vendor_id: str) -> dict | None:
        with self.db.connect() as db:
            return db.execute(
                "SELECT * FROM vendors WHERE vendor_id = %s", (vendor_id,)
            ).fetchone()

    def set_vendor_active(self, vendor_id: str, active: bool) -> dict | None:
        with self.db.connect() as db:
            return db.execute(
                "UPDATE vendors SET active = %s, updated_at = %s WHERE vendor_id = %s "
                "RETURNING *", (active, int(self.clock()), vendor_id),
            ).fetchone()

    # --- requests ---

    def create_request(
        self, move_id: str, snapshot: dict, key: str | None, demo: bool,
    ) -> tuple[dict, bool]:
        """A new request, or the existing one for the same idempotency key (created=False)."""
        now = int(self.clock())
        with self.db.connect() as db:
            if key is not None:
                # Two retries at once: one inserts, the other finds that row.
                db.execute("SELECT 1 FROM moves WHERE id = %s FOR UPDATE", (move_id,))
                found = db.execute(
                    "SELECT * FROM offer_requests WHERE move_id = %s AND idempotency_key = %s",
                    (move_id, key),
                ).fetchone()
                if found is not None:
                    return found, False
            row = db.execute(
                "INSERT INTO offer_requests(request_id, move_id, snapshot, snapshot_hash, "
                "idempotency_key, demo, created_at, expires_at) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s, %s) RETURNING *",
                (f"ofr_{secrets.token_hex(8)}", move_id, Jsonb(snapshot),
                 snapshot_version(snapshot), key, demo, now, now + self.request_seconds),
            ).fetchone()
        return row, True

    def request(self, move_id: str, request_id: str) -> dict | None:
        with self.db.connect() as db:
            row = db.execute(
                "SELECT * FROM offer_requests WHERE move_id = %s AND request_id = %s",
                (move_id, request_id),
            ).fetchone()
        return self._settle(row) if row else None

    def latest_request(self, move_id: str) -> dict | None:
        with self.db.connect() as db:
            row = db.execute(
                "SELECT * FROM offer_requests WHERE move_id = %s "
                "ORDER BY created_at DESC, seq DESC LIMIT 1", (move_id,),
            ).fetchone()
        return self._settle(row) if row else None

    def open_requests(self) -> list[dict]:
        """Requests vendors can still answer, oldest first (demo requests excluded)."""
        with self.db.connect() as db:
            return db.execute(
                "SELECT * FROM offer_requests WHERE NOT closed AND NOT demo "
                "AND expires_at > %s ORDER BY created_at, seq", (int(self.clock()),),
            ).fetchall()

    def request_by_id(self, request_id: str) -> dict | None:
        with self.db.connect() as db:
            return db.execute(
                "SELECT * FROM offer_requests WHERE request_id = %s", (request_id,)
            ).fetchone()

    def close_request(self, request_id: str) -> dict | None:
        with self.db.connect() as db:
            return db.execute(
                "UPDATE offer_requests SET closed = TRUE WHERE request_id = %s RETURNING *",
                (request_id,),
            ).fetchone()

    def status(self, request: dict, offer_count: int) -> str:
        if request["closed"]:
            return "completed" if offer_count else "expired"
        if int(self.clock()) >= request["expires_at"]:
            return "completed" if offer_count else "expired"
        return "partial" if offer_count else "pending"

    def _settle(self, request: dict) -> dict:
        """Let the demo vendors answer once the demo wait is over."""
        if not request["demo"] or request["closed"]:
            return request
        if int(self.clock()) - request["created_at"] < self.demo_seconds:
            return request
        now = int(self.clock())
        with self.db.connect() as db:
            locked = db.execute(
                "SELECT * FROM offer_requests WHERE request_id = %s FOR UPDATE",
                (request["request_id"],),
            ).fetchone()
            if locked["closed"]:
                return locked
            for vendor_id, terms in demo_offers(locked["snapshot"]):
                self._insert_offer(db, f"off_{secrets.token_hex(8)}", 1, locked["request_id"],
                                   vendor_id, "submitted", terms, now)
            return db.execute(
                "UPDATE offer_requests SET closed = TRUE WHERE request_id = %s RETURNING *",
                (locked["request_id"],),
            ).fetchone()

    # --- offers ---

    @staticmethod
    def _insert_offer(db: Connection, offer_id: str, version: int, request_id: str,
                      vendor_id: str, status: str, terms: dict, now: int) -> None:
        db.execute(
            "INSERT INTO vendor_offers(offer_id, version, request_id, vendor_id, status, "
            "terms, created_at) VALUES (%s, %s, %s, %s, %s, %s, %s)",
            (offer_id, version, request_id, vendor_id, status, Jsonb(terms), now),
        )

    def submit_offer(self, request_id: str, vendor_id: str, terms: dict) -> dict:
        """A vendor's offer; sending again for the same request adds a version."""
        now = int(self.clock())
        with self.db.connect() as db:
            request = db.execute(
                "SELECT * FROM offer_requests WHERE request_id = %s FOR UPDATE", (request_id,),
            ).fetchone()
            vendor = db.execute(
                "SELECT * FROM vendors WHERE vendor_id = %s", (vendor_id,)
            ).fetchone()
            if request is None or vendor is None:
                raise LookupError(request_id if request is None else vendor_id)
            if request["closed"] or now >= request["expires_at"] or request["demo"]:
                raise OfferNotAllowed("이미 끝난 제안 요청입니다.")
            if not vendor["active"] or vendor["demo"]:
                raise OfferNotAllowed("제안할 수 없는 업체입니다.")
            previous = db.execute(
                "SELECT offer_id, max(version) AS version FROM vendor_offers "
                "WHERE request_id = %s AND vendor_id = %s GROUP BY offer_id",
                (request_id, vendor_id),
            ).fetchone()
            offer_id = previous["offer_id"] if previous else f"off_{secrets.token_hex(8)}"
            version = previous["version"] + 1 if previous else 1
            self._insert_offer(db, offer_id, version, request_id, vendor_id, "submitted",
                               terms, now)
        return self.offer(offer_id)

    def withdraw_offer(self, offer_id: str) -> dict | None:
        current = self.offer(offer_id)
        if current is None or current["status"] == "withdrawn":
            return current
        with self.db.connect() as db:
            self._insert_offer(db, offer_id, current["version"] + 1, current["request_id"],
                               current["vendor_id"], "withdrawn", current["terms"],
                               int(self.clock()))
        return self.offer(offer_id)

    def offer(self, offer_id: str, version: int | None = None) -> dict | None:
        with self.db.connect() as db:
            if version is None:
                return db.execute(
                    "SELECT * FROM vendor_offers WHERE offer_id = %s "
                    "ORDER BY version DESC LIMIT 1", (offer_id,),
                ).fetchone()
            return db.execute(
                "SELECT * FROM vendor_offers WHERE offer_id = %s AND version = %s",
                (offer_id, version),
            ).fetchone()

    def offers(self, request_id: str) -> list[dict]:
        """The latest version of each offer of a request, oldest offer first."""
        with self.db.connect() as db:
            return db.execute(
                "SELECT DISTINCT ON (o.offer_id) o.*, first.created_at AS first_at "
                "FROM vendor_offers AS o JOIN vendor_offers AS first "
                "ON first.offer_id = o.offer_id AND first.version = 1 "
                "WHERE o.request_id = %s ORDER BY o.offer_id, o.version DESC",
                (request_id,),
            ).fetchall()


def demo_offers(snapshot: dict) -> list[tuple[str, dict]]:
    """Sample offers sized to the request: more items, a higher price."""
    quantity = sum(item["quantity"] for item in snapshot["items"])
    base = 600_000 + 25_000 * quantity
    ladder = any((snapshot.get(role) or {}).get("ladder") == "use"
                 for role in ("origin", "destination"))
    valid_until = (today_kst() + timedelta(days=7)).isoformat()
    checks = ["사다리차 비용 포함 여부"] if ladder else ["현장 추가비 여부"]
    plans = (
        ("vnd_demo_a", base, "semi_pack", ["큰 짐 포장·운반·배치"], ["잔짐 포장·정리"]),
        ("vnd_demo_b", base + 30_000, "semi_pack", ["큰 짐 포장·운반·배치"],
         ["잔짐 포장·정리"]),
        ("vnd_demo_c", base + 180_000, "full_pack", ["모든 짐 포장·운반·정리"], []),
    )
    offers = []
    for vendor_id, amount, move_type, included, customer in plans:
        amount = round(amount, -4)
        deposit = round(amount // 10, -4)
        offers.append((vendor_id, {
            "amount": amount, "currency": "KRW", "amount_type": "estimate",
            "move_type": move_type, "valid_until": valid_until,
            "included_work": included, "excluded_work": ["보관"], "customer_work": customer,
            "extra_checks": checks, "ladder_included": False if ladder else None,
            "site_extra_included": False, "workers": 2, "vehicles": "1톤 1대",
            "deposit": deposit, "balance": amount - deposit,
            "charges": {"freight": round(amount * 0.6, -4),
                        "packing": amount - round(amount * 0.6, -4),
                        "arrangement": 0, "storage": 0, "other": 0},
            "memo": "시연용 가상 업체의 제안입니다. 실제 견적이 아닙니다.",
        }))
    return offers
