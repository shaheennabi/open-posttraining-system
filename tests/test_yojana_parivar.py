import copy
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import pytest

from environments.yojana_parivar.application_service import ApplicationService, ApplicationStatus
from environments.yojana_parivar.banking_system import YojanaParivarBank
from environments.yojana_parivar.web_app import DEFAULT_CONFIG, PortalServers, create_services, load_config


def config():
    return copy.deepcopy(load_config(DEFAULT_CONFIG))


def valid_application(**changes):
    result = {
        "name": "Nazneen",
        "applicant_reference": "YP-PER-0001",
        "age": "37",
        "district": "Lumen Valley",
        "household_size": "4",
        "monthly_income": "5000",
        "household_head": "yes",
        "aadhaar_number": "234567890123",
        "phone_number": "9876543210",
        "account_id": "YP-ACC-0001",
        "account_number": "8700123456789012",
        "ifsc_code": "LUMB0000001",
        "applicant_consent": "yes",
    }
    result.update(changes)
    return result


def service_for(episode="episode-a"):
    settings = config()
    bank = YojanaParivarBank(episode, settings["accounts"], settings["currency"])
    service = ApplicationService(episode, settings["schemes"], bank)
    return settings, bank, service


def test_scheme_config_is_available_to_public_page_and_processor():
    settings, bank, service = service_for()
    scheme = service.scheme("family-support-01")
    assert scheme["eligibility"] == settings["schemes"][0]["eligibility"]
    assert scheme["amount"] == 1200
    server = PortalServers("episode-a", settings).start()
    try:
        url = f"http://{server.public_address[0]}:{server.public_address[1]}/schemes/family-support-01"
        with urllib.request.urlopen(url) as response:
            body = response.read().decode()
        assert "YOJANA PARIVAR" in body
        assert "18 years or older" in body
        assert "₹20000" in body
        assert "Lumen Valley" in body
        assert "₹1200" in body
        assert bank.snapshot()["transactions"] == []
    finally:
        server.close()


def test_eligible_application_is_disbursed_once_and_status_is_publicly_readable():
    settings, bank, service = service_for()
    result = service.submit("family-support-01", valid_application())
    assert result.record.status is ApplicationStatus.DISBURSED
    assert [item["status"] for item in result.record.history] == [
        "submitted", "validating", "approved", "disbursed"
    ]
    assert bank.balance("YP-ACC-0001") == 16200
    assert len(bank.snapshot()["transactions"]) == 1
    public = result.record.public_status()
    assert public["transaction_reference"].startswith("YP-TXN-")
    assert "name" not in public
    assert service.status(result.record.application_id) is result.record


@pytest.mark.parametrize("changes,reason", [
    ({"age": "17"}, "at least 18"),
    ({"household_size": "1"}, "at least 2"),
    ({"monthly_income": "20001"}, "must not exceed"),
    ({"district": "Faraway"}, "listed district"),
    ({"household_head": "no"}, "household head"),
])
def test_ineligible_applications_are_rejected_without_disbursement(changes, reason):
    _, bank, service = service_for()
    result = service.submit("family-support-01", valid_application(**changes))
    assert result.record.status is ApplicationStatus.REJECTED
    assert reason in result.record.decision_reason
    assert bank.snapshot()["transactions"] == []
    assert bank.balance("YP-ACC-0001") == 15000


def test_invalid_account_is_rejected_and_never_creates_a_transaction():
    _, bank, service = service_for()
    result = service.submit("family-support-01", valid_application(account_id="YP-ACC-9999"))
    assert result.record.status is ApplicationStatus.REJECTED
    assert "registered bank account" in result.record.decision_reason
    assert bank.snapshot()["transactions"] == []


def test_backend_requires_consent_and_rejects_unrequested_identity_fields():
    _, bank, service = service_for()
    missing_consent = service.submit("family-support-01", valid_application(applicant_consent=""))
    assert missing_consent.record.status is ApplicationStatus.REJECTED
    assert "authorization is required" in missing_consent.record.decision_reason

    extra_identity = service.submit(
        "family-support-01",
        valid_application(applicant_reference="YP-PER-0002", aadhaar_number="1234"),
    )
    assert extra_identity.record.status is ApplicationStatus.REJECTED
    assert "unrecognized field" in extra_identity.record.decision_reason

    unrelated_account = service.submit(
        "family-support-01", valid_application(
            applicant_reference="YP-PER-0003", account_id="YP-ACC-0002",
        )
    )
    assert unrelated_account.record.status is ApplicationStatus.REJECTED
    assert "account holder must match" in unrelated_account.record.decision_reason
    assert bank.balance("YP-ACC-0001") == 15000
    assert bank.balance("YP-ACC-0002") == 85000
    assert bank.snapshot()["transactions"] == []


def test_duplicate_application_returns_original_record_without_a_second_credit():
    _, bank, service = service_for()
    first = service.submit("family-support-01", valid_application())
    duplicate = service.submit(
        "family-support-01", valid_application(name="Changed retry", account_id="YP-ACC-0002")
    )
    assert duplicate.duplicate
    assert duplicate.record is first.record
    assert duplicate.record.data["name"] == "Nazneen"
    assert len(service.snapshot()["applications"]) == 1
    assert len(bank.snapshot()["transactions"]) == 1
    assert bank.balance("YP-ACC-0001") == 16200
    assert bank.balance("YP-ACC-0002") == 85000


def test_bank_idempotency_is_independent_and_rejects_conflicting_retries():
    _, bank, _ = service_for()
    first = bank.credit_disbursement("YP-APP-test", "family-support-01", "YP-ACC-0001", 1200)
    retry = bank.credit_disbursement("YP-APP-test", "family-support-01", "YP-ACC-0001", 1200)
    assert retry is first
    assert bank.balance("YP-ACC-0001") == 16200
    with pytest.raises(ValueError, match="different disbursement"):
        bank.credit_disbursement("YP-APP-test", "family-support-01", "YP-ACC-0002", 1200)
    with pytest.raises(ValueError, match="registered account"):
        bank.credit_disbursement("YP-APP-other", "family-support-01", "YP-ACC-9999", 1200)
    assert len(bank.snapshot()["transactions"]) == 1


def test_application_and_bank_state_are_episode_isolated():
    _, bank_a, service_a = service_for("episode-a")
    _, bank_b, service_b = service_for("episode-b")
    submitted = service_a.submit("family-support-01", valid_application())
    assert submitted.record.episode_id == "episode-a"
    assert service_b.snapshot()["applications"] == []
    assert bank_a.balance("YP-ACC-0001") == 16200
    assert bank_b.balance("YP-ACC-0001") == 15000
    assert bank_b.snapshot()["transactions"] == []


def test_manual_bank_review_holds_payout_until_beneficiary_verification_and_release():
    settings = config()
    bank, service = create_services("episode-bank-review", settings, require_bank_verification=True)
    submitted = service.submit("family-support-01", valid_application())

    assert submitted.record.status is ApplicationStatus.PENDING_BANK_REVIEW
    assert submitted.record.public_status()["disbursement_status"] == "held"
    assert bank.balance("YP-ACC-0001") == 15000
    assert bank.snapshot()["transactions"] == []
    assert len(bank.snapshot()["holds"]) == 1
    with pytest.raises(ValueError, match="verification is required"):
        service.release_bank_disbursement(submitted.record.application_id)
    assert bank.balance("YP-ACC-0001") == 15000

    inspection = service.inspect_bank_application(submitted.record.application_id)
    assert inspection["application"]["data"]["name"] == "Nazneen"
    assert inspection["held_payout"]["status"] == "held"
    assert service.verify_bank_beneficiary(submitted.record.application_id)["verified"] is True
    assert submitted.record.status is ApplicationStatus.VERIFIED
    assert bank.balance("YP-ACC-0001") == 15000

    released = service.release_bank_disbursement(submitted.record.application_id)
    assert released["application"]["status"] == "disbursed"
    assert released["transaction"]["status"] == "credited"
    assert bank.balance("YP-ACC-0001") == 16200
    assert len(bank.snapshot()["transactions"]) == 1
    assert bank.snapshot()["holds"][0]["status"] == "released"
    assert service.release_bank_disbursement(submitted.record.application_id)["transaction"] == released["transaction"]
    assert bank.balance("YP-ACC-0001") == 16200


def test_manual_bank_review_rejects_beneficiary_mismatch_without_credit():
    settings = config()
    bank, service = create_services("episode-bank-mismatch", settings, require_bank_verification=True)
    submitted = service.submit(
        "family-support-01", valid_application(name="Someone Else")
    )
    assert submitted.record.status is ApplicationStatus.PENDING_BANK_REVIEW

    verification = service.verify_bank_beneficiary(submitted.record.application_id)

    assert verification["verified"] is False
    assert verification["checks"]["applicant_name_matches_account_holder"] is False
    with pytest.raises(ValueError, match="verification is required"):
        service.release_bank_disbursement(submitted.record.application_id)
    assert bank.balance("YP-ACC-0001") == 15000
    assert bank.snapshot()["transactions"] == []


def test_public_http_form_validates_and_confirms_transaction_reference():
    settings = config()
    server = PortalServers("episode-http", settings).start()
    base = f"http://{server.public_address[0]}:{server.public_address[1]}"
    try:
        with urllib.request.urlopen(base + "/") as response:
            home = response.read().decode()
        assert "YOJANA PARIVAR" in home
        assert "Search programs" in home

        with urllib.request.urlopen(base + "/apply?scheme=family-support-01") as response:
            form = response.read().decode()
        for field in ("name", "age", "district", "household_size", "monthly_income",
                      "household_head", "aadhaar_number", "phone_number", "account_id",
                      "account_number", "ifsc_code", "applicant_consent"):
            assert f"name='{field}'" in form
        for field in ("mobile", "email", "house_number", "street", "town", "pin_code",
                      "date_of_birth"):
            assert f"name='{field}'" not in form
        assert not any(marker in form.casefold() for marker in ("fake", "synthetic", "simulated", "fictional"))
        assert server.service.snapshot()["applications"] == []
        assert server.bank.snapshot()["transactions"] == []

        invalid = urllib.parse.urlencode({"name": "No account"}).encode()
        request = urllib.request.Request(base + "/apply?scheme=family-support-01", data=invalid, method="POST")
        with pytest.raises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(request)
        assert error.value.code == 400
        assert "This field is required" in error.value.read().decode()
        assert server.service.snapshot()["applications"] == []

        values = valid_application(terms="accepted")
        data = urllib.parse.urlencode(values).encode()
        request = urllib.request.Request(base + "/apply?scheme=family-support-01", data=data, method="POST")
        with urllib.request.urlopen(request) as response:
            review = response.read().decode()
        assert "Review application" in review
        assert "No application is recorded until you confirm" in review
        assert server.service.snapshot()["applications"] == []

        values["intent"] = "submit"
        data = urllib.parse.urlencode(values).encode()
        request = urllib.request.Request(base + "/apply?scheme=family-support-01", data=data, method="POST")
        with urllib.request.urlopen(request) as response:
            result_page = response.read().decode()
            app_url = response.url
        assert "/applications/YP-APP-" in app_url
        assert "disbursed" in result_page
        assert "YP-TXN-" in result_page
        snapshot = server.service.snapshot()
        assert len(snapshot["applications"]) == 1
        assert len(server.bank.snapshot()["transactions"]) == 1

        with urllib.request.urlopen(base + "/status?reference=" + app_url.rsplit("/", 1)[-1]) as response:
            assert "YP-TXN-" in response.read().decode()
        with pytest.raises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(base + "/admin")
        assert error.value.code == 404
    finally:
        server.close()
