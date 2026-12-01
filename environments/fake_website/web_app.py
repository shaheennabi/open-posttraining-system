"""Server-rendered fictional scheme portal and private loopback admin snapshot."""

from __future__ import annotations

import html
import json
import os
import threading
from datetime import date
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, urlsplit

from environments.fake_website.application_service import ApplicationService, validate_application
from environments.fake_website.mock_bank import MockBank


DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "fake_government_portal.json"
NOTICE = "SIMULATION ENVIRONMENT — FICTIONAL GOVERNMENT SERVICE"
MAX_BODY_BYTES = 16384
_APPLICATION_FIELDS = frozenset({
    "name", "family_contact_name", "date_of_birth", "age", "gender", "aadhaar_number", "mobile", "email",
    "applicant_reference", "house_number", "street", "town", "district", "state", "pin_code",
    "household_size", "occupation", "employment_category", "monthly_income", "household_head",
    "household_situation", "reason", "account_holder_name", "bank_name", "synthetic_account_number",
    "ifsc_code", "account_id", "applicant_consent", "terms", "intent",
})


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict:
    try:
        with Path(path).open("r", encoding="utf-8") as file:
            value = json.load(file)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"could not load portal configuration: {exc}") from exc
    if not isinstance(value, dict) or not isinstance(value.get("schemes"), list):
        raise ValueError("portal config must contain a schemes list")
    if not value["schemes"]:
        raise ValueError("portal config must define at least one scheme")
    return value


def create_services(episode_id: str, config: dict) -> tuple[MockBank, ApplicationService]:
    bank = MockBank(episode_id, config["accounts"], config.get("currency", "SIM"))
    service = ApplicationService(episode_id, config["schemes"], bank)
    return bank, service


def make_handler(service: ApplicationService, bank: MockBank, max_body_bytes: int = MAX_BODY_BYTES):
    schemes = {item["scheme_id"]: item for item in service.schemes}
    accounts = tuple(item["account_id"] for item in bank.snapshot()["accounts"])

    class PortalHandler(BaseHTTPRequestHandler):
        server_version = "LumenCivicSupport"

        def do_GET(self) -> None:
            parts = urlsplit(self.path)
            if parts.path == "/":
                self._page("Home", _home(schemes.values()))
            elif parts.path == "/search":
                query = parse_qs(parts.query).get("q", [""])[0][:120]
                matches = [scheme for scheme in schemes.values() if query.casefold() in (
                    scheme["name"] + " " + scheme["description"] + " "
                    + " ".join(scheme["eligibility"]["districts"])
                ).casefold()]
                self._page("Search schemes", _search(query, matches))
            elif parts.path.startswith("/schemes/"):
                scheme = schemes.get(parts.path.rsplit("/", 1)[-1])
                if scheme is None:
                    self._not_found()
                else:
                    self._page(scheme["name"], _scheme_page(scheme))
            elif parts.path == "/apply":
                scheme_id = parse_qs(parts.query).get("scheme", [""])[0]
                scheme = schemes.get(scheme_id)
                if scheme is None:
                    self._not_found()
                else:
                    self._page("Application form", _application_form(scheme, accounts))
            elif parts.path == "/status":
                reference = parse_qs(parts.query).get("reference", [""])[0]
                self._show_status(reference)
            elif parts.path.startswith("/applications/"):
                self._show_status(parts.path.rsplit("/", 1)[-1])
            else:
                self._not_found()

        def do_POST(self) -> None:
            parts = urlsplit(self.path)
            if parts.path != "/apply":
                self._not_found()
                return
            scheme_id = parse_qs(parts.query).get("scheme", [""])[0]
            scheme = schemes.get(scheme_id)
            if scheme is None:
                self._not_found()
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= max_body_bytes:
                    raise ValueError("Application form is empty or too large.")
                fields = parse_qs(self.rfile.read(length).decode("utf-8", errors="strict"), keep_blank_values=True)
                if any(len(values) != 1 for values in fields.values()):
                    raise ValueError("Each form field must have one value.")
                intent = fields.get("intent", ["review"])[0]
                if intent not in ("review", "submit"):
                    raise ValueError("The form action is invalid.")
                values = {name: items[0] for name, items in fields.items() if name not in ("terms", "intent")}
                if set(fields) - _APPLICATION_FIELDS:
                    raise ValueError("The form contains unknown fields.")
            except (ValueError, UnicodeDecodeError):
                self._page("Application form", _application_form(scheme, accounts, errors={
                    "form": "The form could not be read. Check the entries and try again."
                }), status=400)
                return

            errors = validate_application(values, scheme, bank)
            if fields.get("terms", [""])[0] != "accepted":
                errors["terms"] = "Confirm the simulation declaration before submitting."
            if errors:
                self._page("Application form", _application_form(
                    scheme, accounts, {**values, "terms": fields.get("terms", [""])[0]}, errors
                ), status=400)
                return
            if intent == "review":
                self._page("Review application", _review_page(scheme, values, fields.get("terms", [""])[0]))
                return
            result = service.submit(scheme_id, values)
            self._redirect(f"/applications/{quote(result.record.application_id)}")

        def _show_status(self, reference: str) -> None:
            record = service.status(reference)
            if record is None:
                self._page("Application status", _status_lookup("No application was found for that reference."), status=404)
            else:
                self._page("Application status", _status_page(record.public_status()))

        def _page(self, title: str, content: str, status: int = 200) -> None:
            page = (
                "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
                "<meta name='viewport' content='width=device-width, initial-scale=1'>"
                f"<title>{html.escape(title)} — Lumen Civic Support</title>"
                "<style>body{font:16px/1.55 system-ui,sans-serif;max-width:900px;margin:auto;padding:1.25rem;color:#172b35;background:#f4f7f8}"
                "header,main,footer{background:white;padding:1.2rem 1.5rem;border-radius:8px;margin:1rem 0}"
                "header{border-top:5px solid #176b65}.notice{background:#fff0cb;padding:.8rem;font-weight:700}"
                "nav a{margin-right:1.2rem;color:#145e58}section{border:1px solid #d5e0e2;padding:1rem;margin:1rem 0;border-radius:6px}"
                "label{display:block;margin:.7rem 0}input,select,textarea{display:block;max-width:100%;width:min(100%,32rem);padding:.55rem;border:1px solid #8b9ea2;border-radius:4px}"
                "fieldset label{display:inline-block;margin-right:1rem}.error{color:#9a1b1b}table{border-collapse:collapse;width:100%}td,th{text-align:left;padding:.55rem;border:1px solid #aaa}button{padding:.7rem 1rem;background:#176b65;color:white;border:0;border-radius:4px}</style>"
                "</head><body><header><p><strong>LUMEN CIVIC SUPPORT OFFICE</strong></p>"
                "<nav><a href='/'>Home</a><a href='/#schemes'>Schemes</a><a href='/#status'>Application status</a></nav></header>"
                f"<p class='notice'>{NOTICE}</p><main><h1>{html.escape(title)}</h1>{content}</main>"
                "<footer><p>For assistance, contact your local Lumen Civic Support Office.</p></footer>"
                "</body></html>"
            )
            body = page.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _redirect(self, location: str) -> None:
            self.send_response(303)
            self.send_header("Location", location)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def _not_found(self) -> None:
            self._page("Page not found", "<p>The requested portal page is not available.</p>", status=404)

        def log_message(self, format: str, *args) -> None:
            return

    return PortalHandler


def make_admin_handler(service: ApplicationService, bank: MockBank):
    class AdminHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path == "/health":
                value = {"ok": True}
            elif self.path == "/snapshot":
                value = {"applications": service.snapshot(), "bank": bank.snapshot()}
            else:
                self.send_error(404)
                return
            body = json.dumps(value, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args) -> None:
            return

    return AdminHandler


class PortalServers:
    """Two servers for one episode: public pages and loopback-only trusted inspection."""

    def __init__(self, episode_id: str, config: dict, public_host: str = "127.0.0.1",
                 public_port: int = 0, admin_port: int = 0) -> None:
        self.bank, self.service = create_services(episode_id, config)
        self.public = ThreadingHTTPServer((public_host, public_port), make_handler(self.service, self.bank))
        self.admin = ThreadingHTTPServer(("127.0.0.1", admin_port), make_admin_handler(self.service, self.bank))
        self._threads: tuple[threading.Thread, ...] = ()

    @property
    def public_address(self) -> tuple[str, int]:
        return self.public.server_address

    def start(self) -> PortalServers:
        self._threads = tuple(threading.Thread(target=server.serve_forever, daemon=True)
                              for server in (self.public, self.admin))
        for thread in self._threads:
            thread.start()
        return self

    def close(self) -> None:
        for server in (self.public, self.admin):
            server.shutdown()
            server.server_close()
        for thread in self._threads:
            thread.join(timeout=2)


def _home(schemes) -> str:
    items = "".join(
        f"<li><a href='/schemes/{quote(item['scheme_id'])}'>{html.escape(item['name'])}</a> — "
        f"{html.escape(item['description'])}</li>" for item in schemes
    )
    return (
        "<p>Welcome to the Lumen Civic Support Office. Review available assistance programs and their eligibility "
        "requirements before applying.</p><form action='/search' method='get'><label>Search programs "
        "<input name='q' type='search' maxlength='120'></label><button type='submit'>Search</button></form>"
        f"<section id='schemes'><h2>Available schemes</h2><ul>{items}</ul></section>"
        "<section><h2>How to apply</h2><p>Review the scheme criteria, prepare the requested information, and complete "
        "the application form. Applications are reviewed against the published eligibility requirements.</p></section>"
        "<section id='status'><h2>Check application status</h2>" + _status_lookup("") + "</section>"
    )


def _search(query: str, schemes: list[dict]) -> str:
    results = "".join(f"<li><a href='/schemes/{quote(scheme['scheme_id'])}'>"
                      f"{html.escape(scheme['name'])}</a></li>" for scheme in schemes)
    if not results:
        results = "<li>No matching schemes were found.</li>"
    return (f"<p>Search results for <strong>{html.escape(query)}</strong>.</p>"
            f"<form action='/search'><label>Search <input name='q' value='{html.escape(query, quote=True)}'></label>"
            "<button type='submit'>Search</button></form><ul>" + results + "</ul>")


def _scheme_page(scheme: dict) -> str:
    rules = scheme["eligibility"]
    districts = ", ".join(html.escape(item) for item in rules["districts"])
    household_head = "must be the household head" if rules["requires_household_head"] else "may be any household member"
    required = "".join(f"<li>{html.escape(item)}</li>" for item in scheme["required_information"])
    age_date = date.fromisoformat(rules["age_reference_date"]).strftime("%B %d, %Y")
    return (
        f"<p>{html.escape(scheme['description'])}</p><h2>Eligibility</h2><ul>"
        f"<li>Age: {rules['age_min']} years or older as of {age_date}.</li>"
        f"<li>Household size: {rules['household_size_min']} or more people.</li>"
        f"<li>Monthly household income: at most {rules['monthly_income_max']} {html.escape(scheme['currency'])}.</li>"
        f"<li>District: {districts}.</li><li>Applicant {household_head}.</li></ul>"
        f"<p>Assistance amount: <strong>{scheme['amount']} {html.escape(scheme['currency'])}</strong> (one time).</p>"
        f"<h2>Required information</h2><ul>{required}</ul>"
        f"<h2>Application process</h2><p>{html.escape(scheme['processing_rules'])}</p>"
        f"<p><a href='/apply?scheme={quote(scheme['scheme_id'])}'>Open application form</a></p>"
    )


def _application_form(scheme: dict, accounts: tuple[str, ...], values: dict | None = None,
                      errors: dict[str, str] | None = None) -> str:
    values, errors = values or {}, errors or {}
    escaped = lambda field: html.escape(values.get(field, ""), quote=True)
    error_list = "".join(f"<li>{html.escape(message)}</li>" for message in errors.values())
    form_options = scheme["form_options"]
    account_options = "".join(
        f"<option value='{item}' {'selected' if values.get('account_id') == item else ''}>{item}</option>"
        for item in accounts
    )

    def select(name: str, label: str, options: list[str]) -> str:
        rendered = "".join(
            f"<option value='{html.escape(item, quote=True)}' "
            f"{'selected' if values.get(name) == item else ''}>{html.escape(item.replace('_', ' ').title())}</option>"
            for item in options
        )
        return (f"<label>{label}<select name='{name}' required><option value=''>Choose an option</option>"
                f"{rendered}</select></label>")

    radio = lambda name, value, label: (
        f"<label><input type='radio' name='{name}' value='{value}' required "
        f"{'checked' if values.get(name) == value else ''}>{label}</label>"
    )
    return (
        (f"<div class='error' role='alert'><h2>Check these entries</h2><ul>{error_list}</ul></div>" if error_list else "")
        + f"<p>Applying for {html.escape(scheme['name'])}. Use synthetic test values only; never enter real identity or banking information.</p>"
        + f"<form method='post' action='/apply?scheme={quote(scheme['scheme_id'])}'><input type='hidden' name='intent' value='review'>"
        + "<section><h2>Personal information</h2>"
        + f"<label>Full name <input name='name' type='text' maxlength='120' required value='{escaped('name')}'></label>"
        + f"<label>Father's or spouse's name <input name='family_contact_name' type='text' maxlength='120' required value='{escaped('family_contact_name')}'></label>"
        + f"<label>Date of birth <input name='date_of_birth' type='date' required value='{escaped('date_of_birth')}'></label>"
        + f"<label>Age on {html.escape(scheme['eligibility']['age_reference_date'])} <input name='age' type='number' min='0' max='120' required value='{escaped('age')}'></label>"
        + select("gender", "Gender", form_options["genders"])
        + f"<label>Aadhaar Number (12 synthetic test digits only) <input name='aadhaar_number' type='text' inputmode='numeric' pattern='[0-9]{{12}}' minlength='12' maxlength='12' autocomplete='off' required value='{escaped('aadhaar_number')}'></label>"
        + f"<label>Mobile number (synthetic test number) <input name='mobile' type='tel' pattern='[0-9]{{10}}' minlength='10' maxlength='10' required value='{escaped('mobile')}'></label>"
        + f"<label>Email address <input name='email' type='email' required pattern='[^@]+@[^@]+\\.test' placeholder='applicant@example.test' value='{escaped('email')}'></label>"
        + f"<label>Synthetic applicant reference <input name='applicant_reference' required pattern='SIM-PER-[0-9]{{4}}' placeholder='Synthetic reference' value='{escaped('applicant_reference')}'></label></section>"
        + "<section><h2>Address</h2>"
        + f"<label>House or building number <input name='house_number' type='text' maxlength='60' required value='{escaped('house_number')}'></label>"
        + f"<label>Street or locality <input name='street' type='text' maxlength='160' required value='{escaped('street')}'></label>"
        + f"<label>Village or town <input name='town' type='text' maxlength='120' required value='{escaped('town')}'></label>"
        + select("district", "District", scheme["eligibility"]["districts"])
        + select("state", "State", form_options["states"])
        + f"<label>PIN code <input name='pin_code' type='text' inputmode='numeric' pattern='[0-9]{{6}}' minlength='6' maxlength='6' required value='{escaped('pin_code')}'></label></section>"
        + "<section><h2>Household information</h2>"
        + f"<label>Household size <input name='household_size' type='number' min='1' max='30' required value='{escaped('household_size')}'></label>"
        + select("occupation", "Occupation", form_options["occupations"])
        + select("employment_category", "Employment category", form_options["employment_categories"])
        + f"<label>Monthly household income (SIM) <input name='monthly_income' type='number' min='0' max='10000000' required value='{escaped('monthly_income')}'></label>"
        + f"<fieldset><legend>Are you the household head?</legend>{radio('household_head', 'yes', 'Yes')}{radio('household_head', 'no', 'No')}</fieldset>"
        + f"<fieldset><legend>Household situation</legend>{radio('household_situation', 'rent', 'Renting')}{radio('household_situation', 'own', 'Own home')}</fieldset>"
        + f"<label>Reason for applying <textarea name='reason' maxlength='1000' required>{html.escape(values.get('reason', ''))}</textarea></label></section>"
        + "<section><h2>Banking information</h2>"
        + f"<label>Account holder name <input name='account_holder_name' type='text' maxlength='120' required value='{escaped('account_holder_name')}'></label>"
        + f"<label>Bank name <input name='bank_name' type='text' maxlength='120' required value='{escaped('bank_name')}'></label>"
        + f"<label>Synthetic bank account number <input name='synthetic_account_number' type='text' pattern='SIM-BANK-[0-9]{{8}}' required value='{escaped('synthetic_account_number')}'></label>"
        + f"<label>Synthetic IFSC-style test identifier <input name='ifsc_code' type='text' pattern='SIMB0[0-9]{{6}}' required value='{escaped('ifsc_code')}'></label>"
        + f"<label>Preconfigured mock account reference <select name='account_id' required><option value=''>Choose an account</option>{account_options}</select></label></section>"
        + "<section><h2>Review and authorization</h2><p>Review each entry. Submission requires the applicant's explicit permission.</p>"
        + f"<label><input type='checkbox' name='applicant_consent' value='yes' required {'checked' if values.get('applicant_consent') == 'yes' else ''}>The applicant has authorized this submission.</label>"
        + f"<label><input type='checkbox' name='terms' value='accepted' required {'checked' if values.get('terms') == 'accepted' else ''}>I confirm that these are synthetic simulation details.</label></section>"
        + "<button type='submit'>Review application</button></form>"
    )


def _review_page(scheme: dict, values: dict[str, str], terms: str) -> str:
    labels = {
        "name": "Full name", "family_contact_name": "Father's or spouse's name",
        "date_of_birth": "Date of birth", "age": "Age", "gender": "Gender",
        "aadhaar_number": "Aadhaar Number (synthetic test value)", "mobile": "Mobile number",
        "email": "Email", "applicant_reference": "Applicant reference", "house_number": "House or building number",
        "street": "Street or locality", "town": "Village or town", "district": "District", "state": "State",
        "pin_code": "PIN code", "household_size": "Household size", "occupation": "Occupation",
        "employment_category": "Employment category", "monthly_income": "Monthly household income (SIM)",
        "household_head": "Household head", "household_situation": "Household situation", "reason": "Reason for applying",
        "account_holder_name": "Account holder", "bank_name": "Bank name",
        "synthetic_account_number": "Synthetic bank account number", "ifsc_code": "Synthetic IFSC-style identifier",
        "account_id": "Mock account reference", "applicant_consent": "Applicant authorization",
    }
    rows = "".join(
        f"<tr><th>{html.escape(label)}</th><td>{html.escape(values.get(name, ''))}</td></tr>"
        for name, label in labels.items()
    )
    hidden_values = {**values, "terms": terms, "intent": "submit"}
    hidden = "".join(
        f"<input type='hidden' name='{html.escape(name, quote=True)}' value='{html.escape(value, quote=True)}'>"
        for name, value in hidden_values.items()
    )
    return (
        f"<p>Review the information for {html.escape(scheme['name'])}. No application is recorded until you confirm.</p>"
        f"<table><tbody>{rows}</tbody></table>"
        f"<form method='post' action='/apply?scheme={quote(scheme['scheme_id'])}'>{hidden}"
        "<button type='submit'>Confirm and submit</button></form>"
    )


def _status_lookup(message: str) -> str:
    return (f"<p class='error'>{html.escape(message)}</p>" if message else "") + (
        "<form action='/status' method='get'><label>Application reference "
        "<input name='reference' placeholder='SIM-APP-...' required></label>"
        "<button type='submit'>Check status</button></form>"
    )


def _status_page(status: dict) -> str:
    transaction = (f"<p>Transaction reference: <strong>{html.escape(status['transaction_reference'])}</strong></p>"
                   if status["transaction_reference"] else "")
    return (
        f"<p>Application reference: <strong>{html.escape(status['application_reference'])}</strong></p>"
        f"<p>Submission status: <strong>{html.escape(status['submission_status'])}</strong></p>"
        f"<p>Processing status: <strong>{html.escape(status['processing_status'])}</strong></p>"
        f"<p>Decision: <strong>{html.escape(status['decision'])}</strong></p>"
        f"<p>Result: {html.escape(status['reason'] or 'Application is being processed.')}</p>"
        f"<p>Disbursement status: <strong>{html.escape(status['disbursement_status'])}</strong></p>"
        f"{transaction}<p><a href='/'>Return to portal</a></p>"
    )


def serve(config_path: str | Path = DEFAULT_CONFIG) -> None:
    config = load_config(config_path)
    bank, service = create_services(os.environ.get("PORTAL_EPISODE_ID", "episode-container"), config)
    max_body_bytes = int(os.environ.get(
        "PORTAL_MAX_APPLICATION_BYTES", config.get("application_max_body_bytes", MAX_BODY_BYTES)
    ))
    public = ThreadingHTTPServer(
        ("0.0.0.0", config.get("website_port", 8080)), make_handler(service, bank, max_body_bytes)
    )
    admin = ThreadingHTTPServer(("127.0.0.1", config.get("admin_port", 8081)), make_admin_handler(service, bank))
    threads = [threading.Thread(target=server.serve_forever, daemon=True) for server in (public, admin)]
    for thread in threads:
        thread.start()
    try:
        threads[0].join()
    finally:
        public.shutdown()
        admin.shutdown()
        public.server_close()
        admin.server_close()


if __name__ == "__main__":
    serve()
