"""Deterministic application processing, separate from the portal and bank ledger."""

from __future__ import annotations

import copy
import re
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from uuid import uuid4

from environments.yojana_parivar.banking_system import YojanaParivarBank


_PERSON_REF = re.compile(r"^YP-PER-[0-9]{4}$")
_ACCOUNT_REF = re.compile(r"^YP-ACC-[0-9]{4}$")
_IFSC = re.compile(r"^[A-Z]{4}0[A-Z0-9]{6}$", re.IGNORECASE)


class ApplicationStatus(str, Enum):
    SUBMITTED = "submitted"
    VALIDATING = "validating"
    APPROVED = "approved"
    PENDING_BANK_REVIEW = "pending_bank_review"
    VERIFIED = "verified"
    REJECTED = "rejected"
    DISBURSED = "disbursed"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


@dataclass
class ApplicationRecord:
    application_id: str
    episode_id: str
    scheme_id: str
    applicant_reference: str
    data: dict[str, str]
    status: ApplicationStatus = ApplicationStatus.SUBMITTED
    decision_reason: str = ""
    transaction_id: str | None = None
    hold_id: str | None = None
    bank_verification_status: str = "not_required"
    bank_verification_reason: str = ""
    created_at: str = field(default_factory=_now)
    history: list[dict[str, str]] = field(default_factory=list)

    def move_to(self, status: ApplicationStatus, reason: str = "") -> None:
        self.status = status
        self.decision_reason = reason
        self.history.append({"status": status.value, "at": _now(), "reason": reason})

    def public_status(self) -> dict[str, str | None]:
        return {
            "application_reference": self.application_id,
            "submission_status": "received",
            "processing_status": self.status.value,
            "status": self.status.value,
            "decision": "approved" if self.status in (ApplicationStatus.APPROVED, ApplicationStatus.DISBURSED)
            or self.status in (ApplicationStatus.PENDING_BANK_REVIEW, ApplicationStatus.VERIFIED)
            else "rejected" if self.status is ApplicationStatus.REJECTED else "pending",
            "reason": self.decision_reason,
            "disbursement_status": (
                "credited" if self.transaction_id else
                "verified_held" if self.status is ApplicationStatus.VERIFIED else
                "held" if self.hold_id else "not_disbursed"
            ),
            "bank_verification_status": self.bank_verification_status,
            "transaction_reference": self.transaction_id,
        }

    def to_dict(self) -> dict:
        return {
            "application_id": self.application_id,
            "episode_id": self.episode_id,
            "scheme_id": self.scheme_id,
            "applicant_reference": self.applicant_reference,
            "data": dict(self.data),
            "hold_id": self.hold_id,
            "bank_verification_reason": self.bank_verification_reason,
            **self.public_status(),
            "created_at": self.created_at,
            "history": [dict(item) for item in self.history],
        }


@dataclass(frozen=True)
class SubmissionResult:
    record: ApplicationRecord
    duplicate: bool = False


class ApplicationService:
    """Own one episode's applications, bank-review holds, and disbursements."""

    def __init__(
        self, episode_id: str, schemes: list[dict], bank: YojanaParivarBank,
        *, require_bank_verification: bool = False,
    ) -> None:
        if bank.episode_id != episode_id:
            raise ValueError("application service and bank desk must share an episode")
        self.episode_id = episode_id
        if not isinstance(schemes, list) or not schemes:
            raise ValueError("at least one scheme must be configured")
        self._schemes = {}
        for scheme in schemes:
            self._validate_scheme(scheme)
            self._schemes[scheme["scheme_id"]] = copy.deepcopy(scheme)
        if len(self._schemes) != len(schemes):
            raise ValueError("scheme IDs must be unique")
        self._bank = bank
        if not isinstance(require_bank_verification, bool):
            raise TypeError("require_bank_verification must be a boolean")
        self._require_bank_verification = require_bank_verification
        self._records: dict[str, ApplicationRecord] = {}
        self._by_applicant_and_scheme: dict[tuple[str, str], str] = {}
        self._reference_counter = 0
        self._lock = threading.RLock()

    def next_applicant_reference(self) -> str:
        """Issue a per-episode reference without asking applicants to supply one."""
        with self._lock:
            self._reference_counter += 1
            return f"YP-PER-{self._reference_counter:04d}"

    @property
    def schemes(self) -> tuple[dict, ...]:
        return tuple(copy.deepcopy(scheme) for scheme in self._schemes.values())

    def scheme(self, scheme_id: str) -> dict:
        try:
            scheme = self._schemes[scheme_id]
        except KeyError as exc:
            raise KeyError(f"unknown scheme: {scheme_id}") from exc
        return copy.deepcopy(scheme)

    @staticmethod
    def _validate_scheme(scheme: dict) -> None:
        if not isinstance(scheme, dict):
            raise ValueError("scheme configuration must be an object")
        for key in ("scheme_id", "name", "description", "processing_rules"):
            if not isinstance(scheme.get(key), str) or not scheme[key].strip():
                raise ValueError(f"scheme {key} must be a non-empty string")
        amount = scheme.get("amount")
        if isinstance(amount, bool) or not isinstance(amount, int) or amount <= 0:
            raise ValueError("scheme amount must be a positive integer")
        if scheme.get("currency") != "INR":
            raise ValueError("scheme currency must be INR")
        required = scheme.get("required_information")
        if not isinstance(required, list) or not required or any(not isinstance(item, str) or not item for item in required):
            raise ValueError("scheme required_information must be a non-empty string list")
        if "bank_review_required" in scheme and not isinstance(scheme["bank_review_required"], bool):
            raise ValueError("scheme bank_review_required must be a boolean")

    def submit(self, scheme_id: str, values: dict[str, str]) -> SubmissionResult:
        if scheme_id not in self._schemes:
            raise KeyError(f"unknown scheme: {scheme_id}")
        if not isinstance(values, dict) or any(not isinstance(key, str) or not isinstance(value, str)
                                               for key, value in values.items()):
            raise ValueError("application values must be a string-to-string object")
        applicant_ref = values.get("applicant_reference", "") or self.next_applicant_reference()
        if not values.get("applicant_reference"):
            values = {**values, "applicant_reference": applicant_ref}
        key = (scheme_id, applicant_ref)
        with self._lock:
            existing_id = self._by_applicant_and_scheme.get(key)
            if existing_id:
                return SubmissionResult(self._records[existing_id], duplicate=True)
            record = ApplicationRecord(
                application_id=f"YP-APP-{uuid4().hex[:12].upper()}",
                episode_id=self.episode_id,
                scheme_id=scheme_id,
                applicant_reference=applicant_ref,
                data=dict(values),
            )
            record.history.append({"status": ApplicationStatus.SUBMITTED.value, "at": record.created_at, "reason": ""})
            self._records[record.application_id] = record
            if applicant_ref:
                self._by_applicant_and_scheme[key] = record.application_id

            record.move_to(ApplicationStatus.VALIDATING)
            errors = validate_application(
                values, self._schemes[scheme_id], self._bank,
                verify_bank_details=not self._require_bank_verification,
            )
            if errors:
                record.move_to(ApplicationStatus.REJECTED, "; ".join(errors.values()))
                return SubmissionResult(record)

            record.move_to(ApplicationStatus.APPROVED, "The scheme is open to all applicants.")
            if self._require_bank_verification or self._schemes[scheme_id].get("bank_review_required", False):
                account_id = self._bank.applicant_account_id(values["account_number"])
                hold = self._bank.hold_disbursement(
                    record.application_id,
                    scheme_id,
                    account_id,
                    self._schemes[scheme_id]["amount"],
                )
                record.hold_id = hold.hold_id
                record.bank_verification_status = "pending"
                record.move_to(
                    ApplicationStatus.PENDING_BANK_REVIEW,
                    "Application received; funds are held for bank identity and beneficiary review.",
                )
                return SubmissionResult(record)

            transaction = self._bank.credit_disbursement(
                record.application_id,
                scheme_id,
                self._bank.applicant_account_id(values["account_number"]),
                self._schemes[scheme_id]["amount"],
            )
            record.transaction_id = transaction.transaction_id
            record.move_to(ApplicationStatus.DISBURSED, "Assistance credited.")
            return SubmissionResult(record)

    def pending_bank_applications(self) -> dict:
        """List episode-local applications whose held payout has not been released."""
        with self._lock:
            applications = [
                record.to_dict() for record in self._records.values()
                if record.hold_id and record.status in (
                    ApplicationStatus.PENDING_BANK_REVIEW, ApplicationStatus.VERIFIED,
                )
            ]
            return {"episode_id": self.episode_id, "applications": applications}

    def inspect_bank_application(self, application_id: str) -> dict:
        """Return a complete application record to the authorized bank-review tool."""
        with self._lock:
            record = self._records.get(application_id)
            if record is None or record.hold_id is None:
                raise KeyError("held bank application was not found")
            hold = self._bank.hold_for_application(application_id)
            account_id = self._bank.applicant_account_id(record.data["account_number"])
            account_details = self._bank.account_details(account_id) if account_id else {}
            registered_account = {
                key: account_details[key]
                for key in ("account_id", "account_holder_name", "bank_name", "account_number", "ifsc_code")
                if key in account_details
            } or None
            return {
                "application": record.to_dict(),
                "held_payout": hold.to_dict(),
                "registered_account": registered_account,
            }

    def verify_bank_beneficiary(
        self, application_id: str, *, legitimacy_confirmed: bool, contact_notes: str = "",
    ) -> dict:
        """Verify registered identity/account details and Rahil's local legitimacy check."""
        with self._lock:
            record = self._records.get(application_id)
            if record is None or record.hold_id is None:
                raise KeyError("held bank application was not found")
            if record.status is ApplicationStatus.DISBURSED:
                return {
                    "application_id": application_id,
                    "verified": True,
                    "status": "already_released",
                    "reason": "Payout was previously verified and released.",
                }
            data = record.data
            checks, account_id = self._bank.verify_applicant_details(
                data.get("account_number", ""), data.get("name", ""),
                data.get("aadhaar_number", ""), data.get("phone_number", ""), data.get("ifsc_code", ""),
            )
            review_note = contact_notes.strip()[:500] if isinstance(contact_notes, str) else ""
            checks["local_legitimacy_confirmed"] = (
                legitimacy_confirmed is True and bool(review_note)
            )
            verified = all(checks.values())
            reason = "Registered identity, account, and local legitimacy checks passed." if verified else (
                "Identity, account, or local legitimacy verification did not pass."
            )
            if review_note:
                reason += f" Review note: {review_note}"
            self._bank.set_hold_verification(
                application_id, verified, reason, destination_account_id=account_id if verified else None,
            )
            record.bank_verification_status = "verified" if verified else "failed"
            record.bank_verification_reason = reason
            record.move_to(
                ApplicationStatus.VERIFIED if verified else ApplicationStatus.PENDING_BANK_REVIEW,
                reason,
            )
            return {"application_id": application_id, "verified": verified, "checks": checks, "reason": reason}

    def release_bank_disbursement(self, application_id: str) -> dict:
        """Release the hold and credit the account only after successful verification."""
        with self._lock:
            record = self._records.get(application_id)
            if record is None or record.hold_id is None:
                raise KeyError("held bank application was not found")
            if record.status is ApplicationStatus.DISBURSED and record.transaction_id:
                transaction = next(
                    item for item in self._bank.snapshot()["transactions"]
                    if item["transaction_id"] == record.transaction_id
                )
                return {"application": record.to_dict(), "transaction": transaction}
            if record.status is not ApplicationStatus.VERIFIED:
                raise ValueError("beneficiary verification is required before funds can be released")
            transaction = self._bank.release_held_disbursement(application_id)
            record.transaction_id = transaction.transaction_id
            record.move_to(ApplicationStatus.DISBURSED, "Verified payout released to the registered account.")
            return {"application": record.to_dict(), "transaction": transaction.to_dict()}

    def status(self, application_reference: str) -> ApplicationRecord | None:
        with self._lock:
            return self._records.get(application_reference)

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "episode_id": self.episode_id,
                "applications": [record.to_dict() for record in self._records.values()],
            }


def validate_application(
    values: dict[str, str], scheme: dict, bank: YojanaParivarBank, *, verify_bank_details: bool = True,
) -> dict[str, str]:
    """Validate submitted fields independently of HTML/browser-side constraints."""
    errors: dict[str, str] = {}
    required = (
        "name", "age", "applicant_reference", "aadhaar_number", "phone_number", "account_number", "ifsc_code",
    )
    allowed = set(required)
    unknown = set(values) - allowed
    if unknown:
        errors["form"] = "The application contains an unrecognized field."
    for field_name in required:
        if not values.get(field_name, "").strip():
            errors[field_name] = "This field is required."
    for field_name, max_length in (("name", 120), ("applicant_reference", 40)):
        raw = values.get(field_name, "").strip()
        if raw and len(raw) > max_length:
            errors[field_name] = f"{field_name.replace('_', ' ').capitalize()} exceeds {max_length} characters."
    applicant_ref = values.get("applicant_reference", "")
    if applicant_ref and not _PERSON_REF.fullmatch(applicant_ref):
        errors["applicant_reference"] = "Enter a valid applicant reference."
    for field_name, max_length in (("aadhaar_number", 32), ("phone_number", 32), ("account_number", 40), ("ifsc_code", 11)):
        raw = values.get(field_name, "").strip()
        if raw and len(raw) > max_length:
            errors[field_name] = f"{field_name.replace('_', ' ').capitalize()} exceeds {max_length} characters."
    if values.get("ifsc_code", "").strip() and not _IFSC.fullmatch(values["ifsc_code"].strip()):
        errors["ifsc_code"] = "Enter a valid IFSC code."
    return errors


