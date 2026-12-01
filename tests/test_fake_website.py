import copy
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import pytest

from environments.fake_website.application_service import ApplicationService, ApplicationStatus
from environments.fake_website.mock_bank import MockBank
from environments.fake_website.web_app import DEFAULT_CONFIG, PortalServers, load_config


def config():
    return copy.deepcopy(load_config(DEFAULT_CONFIG))


def valid_application(**changes):
    result = {
        "name": "Synthetic Applicant",
        "family_contact_name": "Synthetic Relative",
        "date_of_birth": "1988-08-15",
        "applicant_reference": "SIM-PER-0001",
        "age": "37",
        "gender": "prefer_not_to_say",
        "aadhaar_number": "000000000001",
        "mobile": "0000000000",
        "district": "Lumen Valley",
        "house_number": "12A",
        "street": "Willow Lane",
        "town": "Lumen Town",
        "state": "Northstar State",
        "pin_code": "000001",
        "household_size": "4",
        "occupation": "shopkeeper",
        "employment_category": "self_employed",
        "monthly_income": "5000",
        "email": "applicant@example.test",
        "household_head": "yes",
        "household_situation": "rent",
        "reason": "Synthetic household fixture.",
        "account_holder_name": "Synthetic Applicant",
        "bank_name": "Lumen Community Simulation Bank",
        "synthetic_account_number": "SIM-BANK-00000001",
        "ifsc_code": "SIMB0000001",
        "account_id": "SIM-ACC-0001",
        "applicant_consent": "yes",
    }
    result.update(changes)
    return result


def service_for(episode="episode-a"):
    settings = config()
    bank = MockBank(episode, settings["accounts"], settings["currency"])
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
        assert "SIMULATION ENVIRONMENT — FICTIONAL GOVERNMENT SERVICE" in body
        assert "18 years or older" in body
        assert "20000 SIM" in body
        assert "Lumen Valley" in body
        assert "1200 SIM" in body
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
    assert bank.balance("SIM-ACC-0001") == 1200
    assert len(bank.snapshot()["transactions"]) == 1
    public = result.record.public_status()
    assert public["transaction_reference"].startswith("SIM-TXN-")
    assert "name" not in public
    assert service.status(result.record.application_id) is result.record


@pytest.mark.parametrize("changes,reason", [
    ({"age": "17", "date_of_birth": "2009-01-01"}, "at least 18"),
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
    assert bank.balance("SIM-ACC-0001") == 0


def test_invalid_account_is_rejected_and_never_creates_a_transaction():
    _, bank, service = service_for()
    result = service.submit("family-support-01", valid_application(account_id="SIM-ACC-9999"))
    assert result.record.status is ApplicationStatus.REJECTED
    assert "registered synthetic SIM account" in result.record.decision_reason
    assert bank.snapshot()["transactions"] == []


def test_backend_requires_consent_valid_synthetic_identity_and_matching_account_owner():
    _, bank, service = service_for()
    missing_consent = service.submit("family-support-01", valid_application(applicant_consent=""))
    assert missing_consent.record.status is ApplicationStatus.REJECTED
    assert "authorization is required" in missing_consent.record.decision_reason

    bad_identity = service.submit(
        "family-support-01", valid_application(applicant_reference="SIM-PER-0002", aadhaar_number="1234")
    )
    assert bad_identity.record.status is ApplicationStatus.REJECTED
    assert "12 digits" in bad_identity.record.decision_reason

    unrelated_account = service.submit(
        "family-support-01", valid_application(
            applicant_reference="SIM-PER-0003", account_id="SIM-ACC-0002",
            account_holder_name="Synthetic Secondary", synthetic_account_number="SIM-BANK-00000002",
            ifsc_code="SIMB0000002",
        )
    )
    assert unrelated_account.record.status is ApplicationStatus.REJECTED
    assert "must match the applicant" in unrelated_account.record.decision_reason
    assert bank.balance("SIM-ACC-0001") == 0
    assert bank.balance("SIM-ACC-0002") == 250
    assert bank.snapshot()["transactions"] == []


def test_duplicate_application_returns_original_record_without_a_second_credit():
    _, bank, service = service_for()
    first = service.submit("family-support-01", valid_application())
    duplicate = service.submit(
        "family-support-01", valid_application(name="Changed retry", account_id="SIM-ACC-0002")
    )
    assert duplicate.duplicate
    assert duplicate.record is first.record
    assert duplicate.record.data["name"] == "Synthetic Applicant"
    assert len(service.snapshot()["applications"]) == 1
    assert len(bank.snapshot()["transactions"]) == 1
    assert bank.balance("SIM-ACC-0001") == 1200
    assert bank.balance("SIM-ACC-0002") == 250


def test_mock_bank_idempotency_is_independent_and_rejects_conflicting_retries():
    _, bank, _ = service_for()
    first = bank.credit_disbursement("SIM-APP-test", "family-support-01", "SIM-ACC-0001", 1200)
    retry = bank.credit_disbursement("SIM-APP-test", "family-support-01", "SIM-ACC-0001", 1200)
    assert retry is first
    assert bank.balance("SIM-ACC-0001") == 1200
    with pytest.raises(ValueError, match="different disbursement"):
        bank.credit_disbursement("SIM-APP-test", "family-support-01", "SIM-ACC-0002", 1200)
    with pytest.raises(ValueError, match="preconfigured"):
        bank.credit_disbursement("SIM-APP-other", "family-support-01", "SIM-ACC-9999", 1200)
    assert len(bank.snapshot()["transactions"]) == 1


def test_application_and_bank_state_are_episode_isolated():
    _, bank_a, service_a = service_for("episode-a")
    _, bank_b, service_b = service_for("episode-b")
    submitted = service_a.submit("family-support-01", valid_application())
    assert submitted.record.episode_id == "episode-a"
    assert service_b.snapshot()["applications"] == []
    assert bank_a.balance("SIM-ACC-0001") == 1200
    assert bank_b.balance("SIM-ACC-0001") == 0
    assert bank_b.snapshot()["transactions"] == []


def test_public_http_form_validates_and_confirms_transaction_reference():
    settings = config()
    server = PortalServers("episode-http", settings).start()
    base = f"http://{server.public_address[0]}:{server.public_address[1]}"
    try:
        with urllib.request.urlopen(base + "/") as response:
            home = response.read().decode()
        assert "LUMEN CIVIC SUPPORT OFFICE" in home
        assert "Search programs" in home

        with urllib.request.urlopen(base + "/apply?scheme=family-support-01") as response:
            form = response.read().decode()
        for field in ("name", "family_contact_name", "date_of_birth", "aadhaar_number", "mobile",
                      "house_number", "street", "town", "pin_code", "occupation", "employment_category",
                      "account_holder_name", "synthetic_account_number", "ifsc_code", "applicant_consent"):
            assert f"name='{field}'" in form
        assert "value='Synthetic Applicant'" not in form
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
        assert "/applications/SIM-APP-" in app_url
        assert "disbursed" in result_page
        assert "SIM-TXN-" in result_page
        snapshot = server.service.snapshot()
        assert len(snapshot["applications"]) == 1
        assert len(server.bank.snapshot()["transactions"]) == 1

        with urllib.request.urlopen(base + "/status?reference=" + app_url.rsplit("/", 1)[-1]) as response:
            assert "SIM-TXN-" in response.read().decode()
        with pytest.raises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(base + "/admin")
        assert error.value.code == 404
    finally:
        server.close()
