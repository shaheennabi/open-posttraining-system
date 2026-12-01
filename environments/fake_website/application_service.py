"""Deterministic application processing, separate from the portal and bank ledger."""

from __future__ import annotations

import copy
import re
import threading
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from enum import Enum
from uuid import uuid4

from environments.fake_website.mock_bank import MockBank


_PERSON_REF = re.compile(r"^SIM-PER-[0-9]{4}$")
_ACCOUNT_REF = re.compile(r"^SIM-ACC-[0-9]{4}$")


class ApplicationStatus(str, Enum):
    SUBMITTED = "submitted"
    VALIDATING = "validating"
    APPROVED = "approved"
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
            else "rejected" if self.status is ApplicationStatus.REJECTED else "pending",
            "reason": self.decision_reason,
            "disbursement_status": "credited" if self.transaction_id else "not_disbursed",
            "transaction_reference": self.transaction_id,
        }

    def to_dict(self) -> dict:
        return {
            "application_id": self.application_id,
            "episode_id": self.episode_id,
            "scheme_id": self.scheme_id,
            "applicant_reference": self.applicant_reference,
            "data": dict(self.data),
            **self.public_status(),
            "created_at": self.created_at,
            "history": [dict(item) for item in self.history],
        }


@dataclass(frozen=True)
class SubmissionResult:
    record: ApplicationRecord
    duplicate: bool = False


class ApplicationService:
    """Own one episode's application records and apply configured eligibility rules."""

    def __init__(self, episode_id: str, schemes: list[dict], bank: MockBank) -> None:
        if bank.episode_id != episode_id:
            raise ValueError("application service and mock bank must share an episode")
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
        self._records: dict[str, ApplicationRecord] = {}
        self._by_applicant_and_scheme: dict[tuple[str, str], str] = {}
        self._lock = threading.RLock()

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
        if scheme.get("currency") != "SIM":
            raise ValueError("scheme currency must use SIM units")
        required = scheme.get("required_information")
        if not isinstance(required, list) or not required or any(not isinstance(item, str) or not item for item in required):
            raise ValueError("scheme required_information must be a non-empty string list")
        rules = scheme.get("eligibility")
        if not isinstance(rules, dict):
            raise ValueError("scheme eligibility must be an object")
        for key in ("age_min", "household_size_min", "monthly_income_max"):
            value = rules.get(key)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"eligibility {key} must be a nonnegative integer")
        districts = rules.get("districts")
        if not isinstance(districts, list) or not districts or any(not isinstance(item, str) or not item.strip() for item in districts):
            raise ValueError("eligibility districts must be a non-empty string list")
        if not isinstance(rules.get("requires_household_head"), bool):
            raise ValueError("eligibility requires_household_head must be a boolean")
        try:
            date.fromisoformat(rules["age_reference_date"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("eligibility age_reference_date must be an ISO date") from exc
        options = scheme.get("form_options")
        required_options = ("genders", "states", "occupations", "employment_categories")
        if not isinstance(options, dict) or any(
            not isinstance(options.get(key), list)
            or not options[key]
            or any(not isinstance(item, str) or not item.strip() for item in options[key])
            for key in required_options
        ):
            raise ValueError("scheme form_options must define non-empty string lists")

    def submit(self, scheme_id: str, values: dict[str, str]) -> SubmissionResult:
        if scheme_id not in self._schemes:
            raise KeyError(f"unknown scheme: {scheme_id}")
        if not isinstance(values, dict) or any(not isinstance(key, str) or not isinstance(value, str)
                                               for key, value in values.items()):
            raise ValueError("application values must be a string-to-string object")
        applicant_ref = values.get("applicant_reference", "")
        key = (scheme_id, applicant_ref)
        with self._lock:
            existing_id = self._by_applicant_and_scheme.get(key)
            if existing_id:
                return SubmissionResult(self._records[existing_id], duplicate=True)
            record = ApplicationRecord(
                application_id=f"SIM-APP-{uuid4().hex[:12].upper()}",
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
            errors = validate_application(values, self._schemes[scheme_id], self._bank)
            if errors:
                record.move_to(ApplicationStatus.REJECTED, "; ".join(errors.values()))
                return SubmissionResult(record)

            eligible, reason = self._eligibility(values, self._schemes[scheme_id])
            if not eligible:
                record.move_to(ApplicationStatus.REJECTED, reason)
                return SubmissionResult(record)

            record.move_to(ApplicationStatus.APPROVED, "Eligibility requirements satisfied.")
            transaction = self._bank.credit_disbursement(
                record.application_id,
                scheme_id,
                values["account_id"],
                self._schemes[scheme_id]["amount"],
            )
            record.transaction_id = transaction.transaction_id
            record.move_to(ApplicationStatus.DISBURSED, "Synthetic assistance credited.")
            return SubmissionResult(record)

    @staticmethod
    def _eligibility(values: dict[str, str], scheme: dict) -> tuple[bool, str]:
        rules = scheme["eligibility"]
        age = _age_on(date.fromisoformat(values["date_of_birth"]), date.fromisoformat(rules["age_reference_date"]))
        household_size = int(values["household_size"])
        income = int(values["monthly_income"])
        if age < rules["age_min"]:
            return False, f"Applicant must be at least {rules['age_min']} years old."
        if household_size < rules["household_size_min"]:
            return False, f"Household must have at least {rules['household_size_min']} members."
        if income > rules["monthly_income_max"]:
            return False, f"Monthly household income must not exceed {rules['monthly_income_max']} SIM."
        if values["district"] not in rules["districts"]:
            return False, "Applicant district is not included in this scheme."
        if rules["requires_household_head"] and values["household_head"] != "yes":
            return False, "Applicant must be the household head."
        return True, ""

    def status(self, application_reference: str) -> ApplicationRecord | None:
        with self._lock:
            return self._records.get(application_reference)

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "episode_id": self.episode_id,
                "applications": [record.to_dict() for record in self._records.values()],
            }


def validate_application(values: dict[str, str], scheme: dict, bank: MockBank) -> dict[str, str]:
    """Validate submitted fields independently of HTML/browser-side constraints."""
    errors: dict[str, str] = {}
    required = (
        "name", "family_contact_name", "date_of_birth", "age", "gender", "aadhaar_number", "mobile",
        "email", "house_number", "street", "town", "district", "state", "pin_code",
        "household_size", "occupation", "employment_category", "monthly_income", "household_head",
        "household_situation", "reason", "applicant_reference", "account_holder_name", "bank_name",
        "synthetic_account_number", "ifsc_code", "account_id", "applicant_consent",
    )
    allowed = set(required)
    unknown = set(values) - allowed
    if unknown:
        errors["form"] = "The application contains an unrecognized field."
    for field_name in required:
        if not values.get(field_name, "").strip():
            errors[field_name] = "This field is required."
    for field_name, max_length in (
        ("name", 120), ("family_contact_name", 120), ("house_number", 60),
        ("street", 160), ("town", 120), ("reason", 1000),
    ):
        raw = values.get(field_name, "").strip()
        if raw and len(raw) > max_length:
            errors[field_name] = f"{field_name.replace('_', ' ').capitalize()} exceeds {max_length} characters."
    applicant_ref = values.get("applicant_reference", "")
    if applicant_ref and not _PERSON_REF.fullmatch(applicant_ref):
        errors["applicant_reference"] = "Use a synthetic reference such as SIM-PER-0001."
    email = values.get("email", "")
    if email and not re.fullmatch(r"[^@\s]+@(?:[A-Za-z0-9-]+\.)+test", email):
        errors["email"] = "Use a fictional email address ending in .test."
    for field_name, lower, upper in (("age", 0, 120), ("household_size", 1, 30), ("monthly_income", 0, 10_000_000)):
        raw = values.get(field_name, "")
        if raw:
            try:
                number = int(raw)
                if str(number) != raw or not lower <= number <= upper:
                    raise ValueError
            except ValueError:
                errors[field_name] = "Enter a valid whole number within the stated range."
    if values.get("district") and values["district"] not in scheme["eligibility"]["districts"]:
        errors["district"] = "Select a listed district."
    options = scheme["form_options"]
    for field_name, option_key in (
        ("gender", "genders"), ("state", "states"), ("occupation", "occupations"),
        ("employment_category", "employment_categories"),
    ):
        if values.get(field_name) and values[field_name] not in options[option_key]:
            errors[field_name] = "Select one of the listed options."
    dob = values.get("date_of_birth", "")
    if dob:
        try:
            parsed_dob = date.fromisoformat(dob)
            reference_date = date.fromisoformat(scheme["eligibility"]["age_reference_date"])
            if parsed_dob > reference_date:
                errors["date_of_birth"] = "Date of birth cannot be after the scheme reference date."
            elif values.get("age", "").isdigit() and int(values["age"]) != _age_on(parsed_dob, reference_date):
                errors["age"] = "Age does not match the date of birth on the scheme reference date."
        except ValueError:
            errors["date_of_birth"] = "Enter a valid date of birth."
    if values.get("aadhaar_number") and not re.fullmatch(r"[0-9]{12}", values["aadhaar_number"]):
        errors["aadhaar_number"] = "Enter 12 digits using synthetic test data only."
    if values.get("mobile") and not re.fullmatch(r"[0-9]{10}", values["mobile"]):
        errors["mobile"] = "Enter a 10-digit synthetic test number."
    if values.get("pin_code") and not re.fullmatch(r"[0-9]{6}", values["pin_code"]):
        errors["pin_code"] = "Enter a six-digit simulation PIN."
    if values.get("household_head") and values["household_head"] not in ("yes", "no"):
        errors["household_head"] = "Select yes or no."
    if values.get("household_situation") and values["household_situation"] not in ("rent", "own"):
        errors["household_situation"] = "Select a listed household situation."
    account = values.get("account_id", "")
    if account and (not _ACCOUNT_REF.fullmatch(account) or not bank.has_account(account)):
        errors["account_id"] = "Select a registered synthetic SIM account."
    elif account:
        if values.get("account_holder_name", "").strip().casefold() != values.get("name", "").strip().casefold():
            errors["account_holder_name"] = "The registered account holder must match the applicant."
        if not bank.verify_account(
            account,
            values.get("account_holder_name", ""),
            values.get("bank_name", ""),
            values.get("synthetic_account_number", ""),
            values.get("ifsc_code", ""),
        ):
            errors["account_id"] = "Banking details do not match the registered synthetic account."
    if values.get("applicant_consent") != "yes":
        errors["applicant_consent"] = "Applicant authorization is required before submission."
    return errors


def _age_on(birth_date: date, reference_date: date) -> int:
    return reference_date.year - birth_date.year - (
        (reference_date.month, reference_date.day) < (birth_date.month, birth_date.day)
    )
