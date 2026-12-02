"""Contract drafts built from the vendor offer the user picks.

The draft uses what the vendor quoted for: the request's snapshot of the list and conditions,
and the offer version picked. Missing values are listed, never guessed. Drafts are never
edited in place; each change is a new version.
"""

import secrets
import time

from psycopg.types.json import Jsonb

from ..db import Database

CHARGE_FIELDS = ("freight", "packing", "arrangement", "storage", "other")


def _address(place: dict | None) -> str | None:
    if not place:
        return None
    return " ".join(part for part in (place["road_address"], place.get("detail_address"))
                    if part)


def build_contract(
    request: dict, offer: dict, vendor: dict, *, customer_name: str | None,
    customer_phone: str | None, special_terms: str | None, based_on_stale_offer: bool,
) -> dict:
    snapshot, terms = request["snapshot"], offer["terms"]
    schedule = snapshot.get("schedule") or {}
    pickup = schedule.get("move_date")
    charges = terms.get("charges") or {}
    content = {
        "offer_id": offer["offer_id"], "offer_version": offer["version"],
        "request_id": request["request_id"], "inventory_version": request["snapshot_hash"],
        "based_on_stale_offer": based_on_stale_offer, "demo": vendor["demo"],
        "amount_type": terms["amount_type"],
        "customer": {"name": customer_name, "phone": customer_phone,
                     "address": _address(snapshot.get("origin"))},
        "vendor": {key: vendor[key] for key in
                   ("name", "phone", "address", "representative", "business_number")},
        "move": {
            "pickup_date": pickup,
            "start_time": schedule["start_time"][:5] if schedule.get("start_time") else None,
            # Same-day moves unless a separate delivery day was saved.
            "delivery_date": snapshot.get("delivery_date") or pickup,
            "origin": _address(snapshot.get("origin")),
            "destination": _address(snapshot.get("destination")),
        },
        "items": [{"label_ko": item["label_ko"], "quantity": item["quantity"],
                   "dimensions_cm": item.get("dimensions_cm") or {},
                   "notes": item.get("notes")}
                  for item in snapshot["items"] if item["quantity"] > 0],
        "work": {
            "move_type": terms["move_type"], "workers": terms.get("workers"),
            "vehicles": terms.get("vehicles"),
            "included_work": terms.get("included_work", []),
            "excluded_work": terms.get("excluded_work", []),
            "customer_work": terms.get("customer_work", []),
            "extra_checks": terms.get("extra_checks", []),
            "ladder_included": terms.get("ladder_included"),
        },
        "charges": {**{name: charges.get(name) for name in CHARGE_FIELDS},
                    "total": terms["amount"]},
        "deposit": terms.get("deposit"), "balance": terms.get("balance"),
        "special_terms": special_terms,
    }
    content["missing_fields"] = missing_fields(content)
    return content


def missing_fields(content: dict) -> list[str]:
    missing = []
    for section, keys in (
        ("customer", ("name", "phone", "address")),
        ("vendor", ("representative", "business_number", "phone", "address")),
        ("move", ("pickup_date", "start_time", "origin", "destination")),
        ("work", ("workers", "vehicles")),
        ("charges", CHARGE_FIELDS),
    ):
        missing += [f"{section}.{key}" for key in keys if content[section][key] is None]
    missing += [key for key in ("deposit", "balance") if content[key] is None]
    return missing


def with_ro(name: str) -> str:
    """Attach 로/으로 to a vendor name: 으로 after a final consonant other than ㄹ."""
    code = ord(name[-1]) - 0xAC00 if name else -1
    final = code % 28 if 0 <= code <= 11171 else 0
    return f"{name}{'로' if final in (0, 8) else '으로'}"


class AlreadyFinal(Exception):
    """The move's vendor is already chosen; its drafts can no longer change."""

    def __init__(self, vendor_name: str | None):
        super().__init__(f"이미 {with_ro(vendor_name or '다른 업체')} 확정했어요.")


class ContractStore:
    def __init__(self, db: Database):
        self.db = db
        # Replaceable so tests can move time forward.
        self.clock = time.time

    @staticmethod
    def _lock_open_move(db, move_id: str) -> None:
        """Lock the move so finalizing and new drafts cannot interleave; refuse if final."""
        db.execute("SELECT 1 FROM moves WHERE id = %s FOR UPDATE", (move_id,))
        final = db.execute(
            "SELECT d.content -> 'vendor' ->> 'name' AS vendor FROM move_final_drafts f "
            "JOIN contract_drafts d ON d.draft_id = f.draft_id WHERE f.move_id = %s "
            "ORDER BY d.version DESC LIMIT 1", (move_id,),
        ).fetchone()
        if final is not None:
            raise AlreadyFinal(final["vendor"])

    def create(self, move_id: str, content: dict) -> dict:
        with self.db.connect() as db:
            self._lock_open_move(db, move_id)
            return db.execute(
                "INSERT INTO contract_drafts(draft_id, version, move_id, offer_id, "
                "offer_version, content, created_at) VALUES (%s, 1, %s, %s, %s, %s, %s) "
                "RETURNING *",
                (f"cdr_{secrets.token_hex(8)}", move_id, content["offer_id"],
                 content["offer_version"], Jsonb(content), int(self.clock())),
            ).fetchone()

    def get(self, move_id: str, draft_id: str, version: int | None = None) -> dict | None:
        query = "SELECT * FROM contract_drafts WHERE move_id = %s AND draft_id = %s "
        with self.db.connect() as db:
            if version is None:
                return db.execute(query + "ORDER BY version DESC LIMIT 1",
                                  (move_id, draft_id)).fetchone()
            return db.execute(query + "AND version = %s",
                              (move_id, draft_id, version)).fetchone()

    def revise(self, move_id: str, draft_id: str, changes: dict) -> dict | None:
        """A new version with the customer details or special terms changed."""
        with self.db.connect() as db:
            self._lock_open_move(db, move_id)
            latest = db.execute(
                "SELECT * FROM contract_drafts WHERE move_id = %s AND draft_id = %s "
                "ORDER BY version DESC LIMIT 1 FOR UPDATE", (move_id, draft_id),
            ).fetchone()
            if latest is None:
                return None
            content = dict(latest["content"])
            customer = dict(content["customer"])
            for field, key in (("customer_name", "name"), ("customer_phone", "phone")):
                if field in changes:
                    customer[key] = changes[field]
            content["customer"] = customer
            if "special_terms" in changes:
                content["special_terms"] = changes["special_terms"]
            content["missing_fields"] = missing_fields(content)
            return db.execute(
                "INSERT INTO contract_drafts(draft_id, version, move_id, offer_id, "
                "offer_version, content, status, created_at) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s, %s) RETURNING *",
                (draft_id, latest["version"] + 1, move_id, latest["offer_id"],
                 latest["offer_version"], Jsonb(content), latest["status"],
                 int(self.clock())),
            ).fetchone()

    def latest_drafts(self, move_id: str) -> tuple[list[dict], str | None]:
        """The latest version of each draft, newest first, and the chosen draft if any."""
        with self.db.connect() as db:
            rows = db.execute(
                "SELECT DISTINCT ON (draft_id) * FROM contract_drafts WHERE move_id = %s "
                "ORDER BY draft_id, version DESC", (move_id,),
            ).fetchall()
            final = db.execute("SELECT draft_id FROM move_final_drafts WHERE move_id = %s",
                               (move_id,)).fetchone()
        rows.sort(key=lambda row: row["created_at"], reverse=True)
        return rows, final["draft_id"] if final else None

    def finalize(self, move_id: str, draft_id: str) -> dict | None:
        """Choose the draft of the vendor the user moved with, as a new 'signed' version.

        Choosing the same draft again returns it unchanged; a different one raises
        AlreadyFinal. None if the move has no such draft.
        """
        with self.db.connect() as db:
            db.execute("SELECT 1 FROM moves WHERE id = %s FOR UPDATE", (move_id,))
            latest = db.execute(
                "SELECT * FROM contract_drafts WHERE move_id = %s AND draft_id = %s "
                "ORDER BY version DESC LIMIT 1", (move_id, draft_id),
            ).fetchone()
            if latest is None:
                return None
            final = db.execute("SELECT draft_id FROM move_final_drafts WHERE move_id = %s",
                               (move_id,)).fetchone()
            if final is not None:
                if final["draft_id"] == draft_id:
                    return latest
                chosen = db.execute(
                    "SELECT content -> 'vendor' ->> 'name' AS vendor FROM contract_drafts "
                    "WHERE draft_id = %s ORDER BY version DESC LIMIT 1", (final["draft_id"],),
                ).fetchone()
                raise AlreadyFinal(chosen["vendor"] if chosen else None)
            now = int(self.clock())
            db.execute("INSERT INTO move_final_drafts(move_id, draft_id, finalized_at) "
                       "VALUES (%s, %s, %s)", (move_id, draft_id, now))
            return db.execute(
                "INSERT INTO contract_drafts(draft_id, version, move_id, offer_id, "
                "offer_version, content, status, created_at) "
                "VALUES (%s, %s, %s, %s, %s, %s, 'signed', %s) RETURNING *",
                (draft_id, latest["version"] + 1, move_id, latest["offer_id"],
                 latest["offer_version"], Jsonb(latest["content"]), now),
            ).fetchone()
