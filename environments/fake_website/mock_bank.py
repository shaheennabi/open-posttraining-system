"""In-memory synthetic account ledger; no external financial integrations."""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from uuid import uuid4


_ACCOUNT_ID = re.compile(r"^SIM-ACC-[0-9]{4}$")
_SIM_ACCOUNT_NUMBER = re.compile(r"^SIM-BANK-[0-9]{8}$")
_SIM_IFSC = re.compile(r"^SIMB0[0-9]{6}$")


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


class MockBank:
    """One episode's configured synthetic accounts and idempotent ledger."""

    def __init__(self, episode_id: str, accounts: list[dict], currency: str = "SIM") -> None:
        if not isinstance(episode_id, str) or not episode_id.strip():
            raise ValueError("episode_id must be a non-empty string")
        if currency != "SIM":
            raise ValueError("mock ledger currency must use SIM units")
        self.episode_id = episode_id
        self.currency = currency
        self._balances: dict[str, int] = {}
        self._account_details: dict[str, dict[str, str]] = {}
        self._transactions: list[BankTransaction] = []
        self._by_application: dict[str, BankTransaction] = {}
        self._lock = threading.RLock()
        for account in accounts:
            base_fields = {"account_id", "initial_balance"}
            detail_fields = {"account_holder_name", "bank_name", "synthetic_account_number", "ifsc_code"}
            if not isinstance(account, dict) or set(account) not in (base_fields, base_fields | detail_fields):
                raise ValueError("each mock account needs account_id and initial_balance, with optional synthetic details")
            account_id, balance = account["account_id"], account["initial_balance"]
            if not isinstance(account_id, str) or not _ACCOUNT_ID.fullmatch(account_id):
                raise ValueError("mock accounts must use SIM-ACC-NNNN identifiers")
            if isinstance(balance, bool) or not isinstance(balance, int) or balance < 0:
                raise ValueError("initial balance must be a nonnegative integer")
            if account_id in self._balances:
                raise ValueError(f"duplicate mock account: {account_id}")
            self._balances[account_id] = balance
            if detail_fields.issubset(account):
                details = {key: account[key] for key in detail_fields}
                for key, value in details.items():
                    if not isinstance(value, str) or not value.strip():
                        raise ValueError(f"{key} must be a non-empty string")
                if not _SIM_ACCOUNT_NUMBER.fullmatch(details["synthetic_account_number"]):
                    raise ValueError("synthetic account number must use SIM-BANK-NNNNNNNN format")
                if not _SIM_IFSC.fullmatch(details["ifsc_code"]):
                    raise ValueError("IFSC-style identifier must use SIMB0NNNNNN format")
                self._account_details[account_id] = details

    def has_account(self, account_id: str) -> bool:
        with self._lock:
            return isinstance(account_id, str) and account_id in self._balances

    def balance(self, account_id: str) -> int:
        with self._lock:
            try:
                return self._balances[account_id]
            except KeyError as exc:
                raise KeyError(f"unknown synthetic account: {account_id}") from exc

    def verify_account(
        self,
        account_id: str,
        account_holder_name: str,
        bank_name: str,
        synthetic_account_number: str,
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
                and details["synthetic_account_number"].upper() == synthetic_account_number.upper()
                and details["ifsc_code"].upper() == ifsc_code.upper()
            )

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
                raise ValueError("destination must be a preconfigured synthetic account")
            transaction = BankTransaction(
                transaction_id=f"SIM-TXN-{uuid4().hex[:12].upper()}",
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
            }
