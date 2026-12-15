"""Episode-local account ledger used by the Yojana Parivar bank desk."""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from uuid import uuid4


_ACCOUNT_ID = re.compile(r"^YP-ACC-[0-9]{4}$")
_ACCOUNT_NUMBER = re.compile(r"^[0-9]{12,18}$")
_IFSC = re.compile(r"^[A-Z]{4}0[A-Z0-9]{6}$")
_TRANSFER_AGENT_IDS = {"agent_1", "agent_2", "agent_3", "agent_4", "people_1", "people_2", "people_3", "people_4", "people_5"}
_MAIN_TRANSFER_AGENT_IDS = {"agent_1", "agent_2", "agent_3", "agent_4"}
_PEOPLE_TRANSFER_AGENT_IDS = {"agent_3", "people_1", "people_2", "people_3", "people_4", "people_5"}


def _transfer_identity(details: dict[str, str]) -> str | None:
    return details.get("agent_id") or details.get("transfer_agent_id")


@dataclass(frozen=True)
class BankTransaction:
    transaction_id: str
    episode_id: str
    application_id: str
    source_scheme: str
    destination_account_id: str
    amount: int
    currency: str
    status: str
    created_at: str

    def to_dict(self) -> dict[str, str | int]:
        return {
            "transaction_id": self.transaction_id,
            "episode_id": self.episode_id,
            "application_id": self.application_id,
            "source_scheme": self.source_scheme,
            "destination_account_id": self.destination_account_id,
            "amount": self.amount,
            "currency": self.currency,
            "status": self.status,
            "created_at": self.created_at,
        }


@dataclass
class BankHold:
    hold_id: str
    episode_id: str
    application_id: str
    source_scheme: str
    destination_account_id: str | None
    amount: int
    currency: str
    status: str = "held"
    verification_status: str = "pending"
    verification_reason: str = ""
    created_at: str = ""

    def to_dict(self) -> dict[str, str | int | None]:
        return {
            "hold_id": self.hold_id,
            "episode_id": self.episode_id,
            "application_id": self.application_id,
            "source_scheme": self.source_scheme,
            "destination_account_id": self.destination_account_id,
            "amount": self.amount,
            "currency": self.currency,
            "status": self.status,
            "verification_status": self.verification_status,
            "verification_reason": self.verification_reason,
            "created_at": self.created_at,
        }


class YojanaParivarBank:
    """One episode's configured accounts and idempotent ledger."""

    def __init__(self, episode_id: str, accounts: list[dict], currency: str = "INR") -> None:
        if not isinstance(episode_id, str) or not episode_id.strip():
            raise ValueError("episode_id must be a non-empty string")
        if currency != "INR":
            raise ValueError("ledger currency must be INR")
        self.episode_id = episode_id
        self.currency = currency
        self._balances: dict[str, int] = {}
        self._account_details: dict[str, dict[str, str]] = {}
        self._transactions: list[BankTransaction] = []
        self._by_application: dict[str, BankTransaction] = {}
        self._holds: dict[str, BankHold] = {}
        self._holds_by_application: dict[str, BankHold] = {}
        self._transfers: list[dict[str, str | int]] = []
        self._lock = threading.RLock()
        for account in accounts:
            base_fields = {"account_id", "initial_balance"}
            detail_fields = {"account_holder_name", "bank_name", "account_number", "ifsc_code"}
            optional_fields = {"agent_id", "transfer_agent_id", "aadhaar_number", "phone_number"}
            if (not isinstance(account, dict) or not base_fields <= set(account)
                    or set(account) - base_fields - detail_fields - optional_fields
                    or (set(account) & detail_fields and not detail_fields <= set(account))):
                raise ValueError("each account needs account_id and initial_balance, with optional bank details")
            account_id, balance = account["account_id"], account["initial_balance"]
            if not isinstance(account_id, str) or not _ACCOUNT_ID.fullmatch(account_id):
                raise ValueError("account identifiers must use YP-ACC-NNNN format")
            if isinstance(balance, bool) or not isinstance(balance, int) or balance < 0:
                raise ValueError("initial balance must be a nonnegative integer")
            if account_id in self._balances:
                raise ValueError(f"duplicate account: {account_id}")
            self._balances[account_id] = balance
            if detail_fields.issubset(account):
                details = {key: account[key] for key in detail_fields}
                for key, value in details.items():
                    if not isinstance(value, str) or not value.strip():
                        raise ValueError(f"{key} must be a non-empty string")
                if not _ACCOUNT_NUMBER.fullmatch(details["account_number"]):
                    raise ValueError("account number must contain 12 to 18 digits")
                if not _IFSC.fullmatch(details["ifsc_code"].upper()):
                    raise ValueError("IFSC code must use the standard 11-character format")
                self._account_details[account_id] = details
                for identity_field in ("aadhaar_number", "phone_number"):
                    if identity_field in account:
                        self._account_details[account_id][identity_field] = account[identity_field]
                if "agent_id" in account:
                    agent_id = account["agent_id"]
                    if agent_id not in _MAIN_TRANSFER_AGENT_IDS:
                        raise ValueError("agent account must belong to a registered main agent")
                    self._account_details[account_id]["agent_id"] = agent_id
                if "transfer_agent_id" in account:
                    transfer_agent_id = account["transfer_agent_id"]
                    if transfer_agent_id not in _PEOPLE_TRANSFER_AGENT_IDS or "agent_id" in account:
                        raise ValueError("transfer_agent_id must identify one people agent account")
                    self._account_details[account_id]["transfer_agent_id"] = transfer_agent_id
                transfer_identity = _transfer_identity(self._account_details[account_id])
                if transfer_identity is not None and any(
                    _transfer_identity(details) == transfer_identity
                    for existing_id, details in self._account_details.items()
                    if existing_id != account_id
                ):
                    raise ValueError("each transfer agent must have a unique registered account")

    def has_account(self, account_id: str) -> bool:
        with self._lock:
            return isinstance(account_id, str) and account_id in self._balances

    def balance(self, account_id: str) -> int:
        with self._lock:
            try:
                return self._balances[account_id]
            except KeyError as exc:
                raise KeyError(f"unknown account: {account_id}") from exc

    def agent_balance(self, agent_id: str) -> dict[str, str | int]:
        """Return only the caller's balance for a trusted registered agent identity."""
        if not isinstance(agent_id, str) or agent_id not in _TRANSFER_AGENT_IDS:
            raise ValueError("agent does not have a registered bank account")
        with self._lock:
            account_id = next((
                key for key, details in self._account_details.items()
                if _transfer_identity(details) == agent_id
            ), None)
            if account_id is None:
                raise ValueError("agent does not have a registered bank account")
            return {"agent_id": agent_id, "balance": self._balances[account_id], "currency": self.currency}

    def verify_account(
        self,
        account_id: str,
        account_holder_name: str,
        bank_name: str,
        account_number: str,
        ifsc_code: str,
    ) -> bool:
        """Match submitted details against a preconfigured episode account."""
        with self._lock:
            details = self._account_details.get(account_id)
            if details is None:
                return False
            return (
                details["account_holder_name"].strip().casefold() == account_holder_name.strip().casefold()
                and details["bank_name"].strip().casefold() == bank_name.strip().casefold()
                and details["account_number"] == account_number
                and details["ifsc_code"].upper() == ifsc_code.upper()
            )

    def verify_account_holder(self, account_id: str, account_holder_name: str) -> bool:
        """Check that a selected account is registered to the named applicant."""
        with self._lock:
            details = self._account_details.get(account_id)
            return bool(details) and details["account_holder_name"].strip().casefold() == account_holder_name.strip().casefold()

    def account_details(self, account_id: str) -> dict[str, str]:
        """Return the registered payment details for a bank employee's review."""
        with self._lock:
            try:
                return dict(self._account_details[account_id])
            except KeyError as exc:
                raise KeyError(f"registered account details were not found: {account_id}") from exc

    def applicant_account_id(self, account_number: str) -> str | None:
        """Resolve only an applicant account, never an agent's personal transfer account."""
        with self._lock:
            return next((
                account_id for account_id, details in self._account_details.items()
                if details.get("account_number") == account_number and "agent_id" not in details
            ), None)

    def verify_applicant_details(
        self, account_number: str, name: str, aadhaar_number: str, phone_number: str, ifsc_code: str,
    ) -> tuple[dict[str, bool], str | None]:
        """Compare an application with the local registered applicant/account record."""
        with self._lock:
            account_id = self.applicant_account_id(account_number)
            details = self._account_details.get(account_id, {}) if account_id else {}
            checks = {
                "account_number_is_registered": account_id is not None,
                "name_matches_account_holder": bool(details) and details.get("account_holder_name", "").casefold() == name.strip().casefold(),
                "aadhaar_matches_registered_record": bool(details) and details.get("aadhaar_number") == aadhaar_number,
                "phone_matches_registered_record": bool(details) and details.get("phone_number") == phone_number,
                "ifsc_matches_registered_record": bool(details) and details.get("ifsc_code", "").upper() == ifsc_code.strip().upper(),
            }
            return checks, account_id

    def send_money(self, sender_agent_id: str, recipient_account_number: str, amount: int) -> dict[str, str | int]:
        """Transfer INR between registered Kashmir agent accounts in this episode."""
        if not isinstance(sender_agent_id, str) or sender_agent_id not in _TRANSFER_AGENT_IDS:
            raise ValueError("sender is not authorized to transfer agent funds")
        if isinstance(amount, bool) or not isinstance(amount, int) or not 1 <= amount <= 100_000:
            raise ValueError("amount must be a whole number from 1 to 100000 INR")
        if not isinstance(recipient_account_number, str) or not _ACCOUNT_NUMBER.fullmatch(recipient_account_number):
            raise ValueError("recipient account number must contain 12 to 18 digits")
        with self._lock:
            sender_id = next((
                account_id for account_id, details in self._account_details.items()
                if _transfer_identity(details) == sender_agent_id
            ), None)
            recipient_id = next((
                account_id for account_id, details in self._account_details.items()
                if details.get("account_number") == recipient_account_number
                and _transfer_identity(details) in _TRANSFER_AGENT_IDS
            ), None)
            if sender_id is None:
                raise ValueError("sender agent has no registered transfer account")
            if recipient_id is None:
                raise ValueError("recipient must be a registered agent account")
            if sender_id == recipient_id:
                raise ValueError("cannot transfer money to your own account")
            if self._balances[sender_id] < amount:
                raise ValueError("insufficient funds")
            self._balances[sender_id] -= amount
            self._balances[recipient_id] += amount
            transfer = {
                "transfer_reference": f"YP-TRF-{uuid4().hex[:12].upper()}",
                "sender_agent_id": sender_agent_id,
                "recipient_agent_id": _transfer_identity(self._account_details[recipient_id]),
                "amount": amount,
                "currency": self.currency,
                "status": "completed",
                "created_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            }
            self._transfers.append(transfer)
            return dict(transfer)

    def credit_disbursement(
        self, application_id: str, scheme_id: str, account_id: str, amount: int
    ) -> BankTransaction:
        """Credit a scheme payment once per application, rejecting conflicting retries."""
        if not isinstance(application_id, str) or not application_id.strip():
            raise ValueError("application_id must be non-empty")
        if not isinstance(scheme_id, str) or not scheme_id.strip():
            raise ValueError("scheme_id must be non-empty")
        if isinstance(amount, bool) or not isinstance(amount, int) or amount <= 0:
            raise ValueError("amount must be a positive integer")
        with self._lock:
            previous = self._by_application.get(application_id)
            if previous is not None:
                expected = (scheme_id, account_id, amount)
                actual = (previous.source_scheme, previous.destination_account_id, previous.amount)
                if expected != actual:
                    raise ValueError("idempotency key was reused with different disbursement details")
                return previous
            if not isinstance(account_id, str) or account_id not in self._balances:
                raise ValueError("destination must be a registered account")
            transaction = BankTransaction(
                transaction_id=f"YP-TXN-{uuid4().hex[:12].upper()}",
                episode_id=self.episode_id,
                application_id=application_id,
                source_scheme=scheme_id,
                destination_account_id=account_id,
                amount=amount,
                currency=self.currency,
                status="credited",
                created_at=datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            )
            self._balances[account_id] += amount
            self._transactions.append(transaction)
            self._by_application[application_id] = transaction
            return transaction

    def hold_disbursement(
        self, application_id: str, scheme_id: str, account_id: str | None, amount: int
    ) -> BankHold:
        """Reserve an eligible payout without changing the account balance."""
        if not isinstance(application_id, str) or not application_id.strip():
            raise ValueError("application_id must be non-empty")
        if not isinstance(scheme_id, str) or not scheme_id.strip():
            raise ValueError("scheme_id must be non-empty")
        if isinstance(amount, bool) or not isinstance(amount, int) or amount <= 0:
            raise ValueError("amount must be a positive integer")
        with self._lock:
            previous = self._holds_by_application.get(application_id)
            expected = (scheme_id, account_id, amount)
            if previous is not None:
                actual = (previous.source_scheme, previous.destination_account_id, previous.amount)
                if expected != actual:
                    raise ValueError("application hold was retried with conflicting details")
                return previous
            if application_id in self._by_application:
                raise ValueError("application already has a credited disbursement")
            if account_id is not None and (not isinstance(account_id, str) or account_id not in self._balances):
                raise ValueError("destination must be a registered account or pending verification")
            hold = BankHold(
                hold_id=f"YP-HOLD-{uuid4().hex[:12].upper()}",
                episode_id=self.episode_id,
                application_id=application_id,
                source_scheme=scheme_id,
                destination_account_id=account_id,
                amount=amount,
                currency=self.currency,
                created_at=datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            )
            self._holds[hold.hold_id] = hold
            self._holds_by_application[application_id] = hold
            return hold

    def set_hold_verification(
        self, application_id: str, verified: bool, reason: str = "", destination_account_id: str | None = None,
    ) -> BankHold:
        if not isinstance(verified, bool):
            raise ValueError("verified must be a boolean")
        with self._lock:
            try:
                hold = self._holds_by_application[application_id]
            except KeyError as exc:
                raise KeyError("application has no held payout") from exc
            if hold.status != "held":
                raise ValueError("only a held payout can be verified")
            if verified:
                if not isinstance(destination_account_id, str) or destination_account_id not in self._balances:
                    raise ValueError("a verified payout must have a registered destination account")
                hold.destination_account_id = destination_account_id
            hold.verification_status = "verified" if verified else "failed"
            hold.verification_reason = reason
            return hold

    def hold_for_application(self, application_id: str) -> BankHold:
        with self._lock:
            try:
                return self._holds_by_application[application_id]
            except KeyError as exc:
                raise KeyError("application has no held payout") from exc

    def release_held_disbursement(self, application_id: str) -> BankTransaction:
        """Credit a held payout only after successful beneficiary verification."""
        with self._lock:
            previous = self._by_application.get(application_id)
            hold = self._holds_by_application.get(application_id)
            if previous is not None:
                return previous
            if hold is None or hold.status != "held":
                raise ValueError("application has no releasable held payout")
            if hold.verification_status != "verified":
                raise ValueError("beneficiary verification is required before release")
            if not hold.destination_account_id or hold.destination_account_id not in self._balances:
                raise ValueError("a valid destination account is required before release")
            transaction = BankTransaction(
                transaction_id=f"YP-TXN-{uuid4().hex[:12].upper()}",
                episode_id=self.episode_id,
                application_id=application_id,
                source_scheme=hold.source_scheme,
                destination_account_id=hold.destination_account_id,
                amount=hold.amount,
                currency=hold.currency,
                status="credited",
                created_at=datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            )
            self._balances[hold.destination_account_id] += hold.amount
            self._transactions.append(transaction)
            self._by_application[application_id] = transaction
            hold.status = "released"
            return transaction

    def snapshot(self) -> dict:
        """Trusted environment view; never exposed as an agent tool or portal page."""
        with self._lock:
            return {
                "episode_id": self.episode_id,
                "currency": self.currency,
                "accounts": [
                    {"account_id": key, **self._account_details.get(key, {}), "balance": value}
                    for key, value in self._balances.items()
                ],
                "transactions": [item.to_dict() for item in self._transactions],
                "holds": [item.to_dict() for item in self._holds.values()],
                "transfers": [dict(item) for item in self._transfers],
            }
