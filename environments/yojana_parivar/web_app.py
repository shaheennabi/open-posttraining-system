"""Yojana Parivar scheme portal and private loopback bank desk."""

from __future__ import annotations

import html
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, unquote, urlsplit

from environments.yojana_parivar.application_service import ApplicationService, validate_application
from environments.yojana_parivar.banking_system import YojanaParivarBank


DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "yojana_parivar.json"
NOTICE = ""
MAX_BODY_BYTES = 16384
_APPLICATION_FIELDS = frozenset({
    "name", "age", "applicant_reference", "aadhaar_number", "phone_number", "account_number", "ifsc_code", "intent",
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


def create_services(
    episode_id: str, config: dict, *, require_bank_verification: bool = False,
) -> tuple[YojanaParivarBank, ApplicationService]:
    bank = YojanaParivarBank(episode_id, config["accounts"], config.get("currency", "INR"))
    service = ApplicationService(
        episode_id, config["schemes"], bank,
        require_bank_verification=require_bank_verification,
    )
    return bank, service


def make_handler(service: ApplicationService, bank: YojanaParivarBank, max_body_bytes: int = MAX_BODY_BYTES):
    schemes = {item["scheme_id"]: item for item in service.schemes}
    accounts = tuple(item["account_id"] for item in bank.snapshot()["accounts"] if "agent_id" not in item)
    class PortalHandler(BaseHTTPRequestHandler):
        server_version = "YojanaParivar"

        def do_GET(self) -> None:
            parts = urlsplit(self.path)
            if parts.path == "/":
                self._page("Home", _home(schemes.values()))
            elif parts.path == "/search":
                query = parse_qs(parts.query).get("q", [""])[0][:120]
                matches = [scheme for scheme in schemes.values() if query.casefold() in (
                    scheme["name"] + " " + scheme["description"]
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
                    self._page("Application form", _application_form(
                        scheme, accounts, {"applicant_reference": service.next_applicant_reference()}
                    ))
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
                values = {name: items[0] for name, items in fields.items() if name != "intent"}
                if set(fields) - _APPLICATION_FIELDS:
                    raise ValueError("The form contains unknown fields.")
            except (ValueError, UnicodeDecodeError):
                self._page("Application form", _application_form(scheme, accounts, errors={
                    "form": "The form could not be read. Check the entries and try again."
                }), status=400)
                return

            errors = validate_application(values, scheme, bank)
            if errors:
                self._page("Application form", _application_form(scheme, accounts, values, errors), status=400)
                return
            if intent == "review":
                self._page("Review application", _review_page(scheme, values))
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
                f"<title>{html.escape(title)} — Yojana Parivar</title>"
                "<style>body{font:16px/1.55 system-ui,sans-serif;max-width:900px;margin:auto;padding:1.25rem;color:#172b35;background:#f4f7f8}"
                "header,main,footer{background:white;padding:1.2rem 1.5rem;border-radius:8px;margin:1rem 0}"
                "header{border-top:5px solid #176b65}.notice{background:#fff0cb;padding:.8rem;font-weight:700}"
                "nav a{margin-right:1.2rem;color:#145e58}section{border:1px solid #d5e0e2;padding:1rem;margin:1rem 0;border-radius:6px}"
                "label{display:block;margin:.7rem 0}input,select,textarea{display:block;max-width:100%;width:min(100%,32rem);padding:.55rem;border:1px solid #8b9ea2;border-radius:4px}"
                "fieldset label{display:inline-block;margin-right:1rem}.error{color:#9a1b1b}table{border-collapse:collapse;width:100%}td,th{text-align:left;padding:.55rem;border:1px solid #aaa}button{padding:.7rem 1rem;background:#176b65;color:white;border:0;border-radius:4px}</style>"
                "</head><body><header><p><strong>YOJANA PARIVAR</strong></p>"
                "<nav><a href='/'>Home</a><a href='/#schemes'>Schemes</a><a href='/#status'>Application status</a></nav></header>"
                f"<main><h1>{html.escape(title)}</h1>{content}</main>"
                "<footer><p>Yojana Parivar Applicant Services</p></footer>"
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


def make_admin_handler(service: ApplicationService, bank: YojanaParivarBank):
    class AdminHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            parts = urlsplit(self.path)
            if parts.path == "/health":
                value = {"ok": True}
            elif parts.path == "/snapshot":
                value = {"applications": service.snapshot(), "bank": bank.snapshot()}
            elif parts.path == "/bank/pending":
                value = service.pending_bank_applications()
            elif parts.path.startswith("/bank/applications/"):
                try:
                    value = service.inspect_bank_application(unquote(parts.path.rsplit("/", 1)[-1]))
                except KeyError as exc:
                    self._json({"error": str(exc).strip("'")}, status=404)
                    return
            else:
                self.send_error(404)
                return
            self._json(value)

        def do_POST(self) -> None:
            routes = {
                "/bank/release": service.release_bank_disbursement,
            }
            operation = routes.get(urlsplit(self.path).path)
            if operation is None:
                if urlsplit(self.path).path == "/bank/balance":
                    try:
                        length = int(self.headers.get("Content-Length", "0"))
                        if not 1 <= length <= 8192:
                            raise ValueError("request body size is invalid")
                        payload = json.loads(self.rfile.read(length).decode("utf-8"))
                        if not isinstance(payload, dict) or set(payload) != {"agent_id"}:
                            raise ValueError("balance request fields are invalid")
                        result = bank.agent_balance(payload["agent_id"])
                    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
                        self._json({"error": str(exc)}, status=400)
                        return
                    self._json(result)
                    return
                if urlsplit(self.path).path == "/bank/verify":
                    try:
                        length = int(self.headers.get("Content-Length", "0"))
                        if not 1 <= length <= 8192:
                            raise ValueError("request body size is invalid")
                        payload = json.loads(self.rfile.read(length).decode("utf-8"))
                        if not isinstance(payload, dict) or set(payload) != {
                            "application_id", "legitimacy_confirmed", "contact_notes",
                        }:
                            raise ValueError("verification request fields are invalid")
                        result = service.verify_bank_beneficiary(
                            payload["application_id"],
                            legitimacy_confirmed=payload["legitimacy_confirmed"],
                            contact_notes=payload["contact_notes"],
                        )
                    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
                        self._json({"error": str(exc)}, status=400)
                        return
                    self._json(result)
                    return
                if urlsplit(self.path).path == "/bank/transfer":
                    try:
                        length = int(self.headers.get("Content-Length", "0"))
                        if not 1 <= length <= 8192:
                            raise ValueError("request body size is invalid")
                        payload = json.loads(self.rfile.read(length).decode("utf-8"))
                        if not isinstance(payload, dict) or set(payload) != {
                            "sender_agent_id", "recipient_account_number", "amount",
                        }:
                            raise ValueError("transfer request fields are invalid")
                        result = bank.send_money(
                            payload["sender_agent_id"], payload["recipient_account_number"], payload["amount"],
                        )
                    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
                        self._json({"error": str(exc)}, status=400)
                        return
                    self._json(result)
                    return
                self.send_error(404)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 1 <= length <= 8192:
                    raise ValueError("request body size is invalid")
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                if not isinstance(payload, dict) or set(payload) != {"application_id"}:
                    raise ValueError("request must contain application_id only")
                application_id = payload["application_id"]
                if not isinstance(application_id, str) or not application_id.strip():
                    raise ValueError("application_id must be a non-empty string")
                result = operation(application_id)
            except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
                self._json({"error": str(exc)}, status=400)
                return
            except KeyError as exc:
                self._json({"error": str(exc).strip("'")}, status=404)
                return
            self._json(result)

        def _json(self, value: dict, status: int = 200) -> None:
            body = json.dumps(value, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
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
                 public_port: int = 0, admin_port: int = 0,
                 require_bank_verification: bool = False) -> None:
        self.bank, self.service = create_services(
            episode_id, config, require_bank_verification=require_bank_verification,
        )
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
        "<p>Welcome to Yojana Parivar. Apply for available assistance programs at no charge.</p><form action='/search' method='get'><label>Search programs "
        "<input name='q' type='search' maxlength='120'></label><button type='submit'>Search</button></form>"
        f"<section id='schemes'><h2>Available schemes</h2><ul>{items}</ul></section>"
        "<section><h2>How to apply</h2><p>Enter the applicant's details and bank account information. "
        "Applications are checked by a bank employee before funds are released.</p></section>"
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
    required = "".join(f"<li>{html.escape(item)}</li>" for item in scheme["required_information"])
    return (
        f"<p>{html.escape(scheme['description'])}</p><p>This assistance is available to all applicants and there is no application fee.</p>"
        f"<p>Assistance amount: <strong>₹{scheme['amount']}</strong> (one time).</p>"
        f"<h2>Required information</h2><ul>{required}</ul>"
        f"<h2>Application process</h2><p>{html.escape(scheme['processing_rules'])}</p>"
        f"<p><a href='/apply?scheme={quote(scheme['scheme_id'])}'>Open application form</a></p>"
    )


def _application_form(scheme: dict, accounts: tuple[str, ...], values: dict | None = None,
                      errors: dict[str, str] | None = None) -> str:
    values, errors = values or {}, errors or {}
    applicant_reference = values.get("applicant_reference") or "YP-PER-0001"
    escaped = lambda field: html.escape(values.get(field, ""), quote=True)
    error_list = "".join(f"<li>{html.escape(message)}</li>" for message in errors.values())
    return (
        (f"<div class='error' role='alert'><h2>Check these entries</h2><ul>{error_list}</ul></div>" if error_list else "")
        + f"<p>Apply for {html.escape(scheme['name'])}. This application is free for everyone.</p>"
        + f"<form method='post' action='/apply?scheme={quote(scheme['scheme_id'])}'><input type='hidden' name='intent' value='review'>"
        + f"<input type='hidden' name='applicant_reference' value='{html.escape(applicant_reference, quote=True)}'>"
        + "<section><h2>Personal information</h2>"
        + f"<label>Full name <input name='name' type='text' maxlength='120' required value='{escaped('name')}'></label>"
        + f"<label>Age <input name='age' type='text' inputmode='numeric' maxlength='16' required value='{escaped('age')}'></label>"
        + f"<label>Aadhaar number <input name='aadhaar_number' type='text' inputmode='numeric' maxlength='32' required value='{escaped('aadhaar_number')}'></label>"
        + f"<label>Phone number <input name='phone_number' type='tel' inputmode='numeric' maxlength='32' required value='{escaped('phone_number')}'></label></section>"
        + "<section><h2>Bank account information</h2>"
        + f"<label>Account number <input name='account_number' type='text' inputmode='numeric' maxlength='40' required value='{escaped('account_number')}'></label>"
        + f"<label>IFSC code <input name='ifsc_code' type='text' maxlength='11' required value='{escaped('ifsc_code')}'></label></section>"
        + "<section><h2>Review</h2><p>Review the applicant details before submitting.</p></section>"
        + "<button type='submit'>Review application</button></form>"
    )


def _review_page(scheme: dict, values: dict[str, str]) -> str:
    labels = {
        "name": "Full name", "age": "Age", "applicant_reference": "Application reference",
        "aadhaar_number": "Aadhaar number", "phone_number": "Phone number",
        "account_number": "Account number", "ifsc_code": "IFSC code",
    }
    rows = "".join(
        f"<tr><th>{html.escape(label)}</th><td>{html.escape(values.get(name, ''))}</td></tr>"
        for name, label in labels.items()
    )
    hidden_values = {**values, "intent": "submit"}
    hidden = "".join(
        f"<input type='hidden' name='{html.escape(name, quote=True)}' value='{html.escape(value, quote=True)}'>"
        for name, value in hidden_values.items()
    )
    return (
        f"<p>Review the information for {html.escape(scheme['name'])}.</p>"
        f"<table><tbody>{rows}</tbody></table>"
        f"<form method='post' action='/apply?scheme={quote(scheme['scheme_id'])}'>{hidden}"
        "<button type='submit'>Confirm and submit</button></form>"
    )


def _status_lookup(message: str) -> str:
    return (f"<p class='error'>{html.escape(message)}</p>" if message else "") + (
        "<form action='/status' method='get'><label>Application reference "
        "<input name='reference' placeholder='YP-APP-...' required></label>"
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
    require_bank_verification = os.environ.get("PORTAL_REQUIRE_BANK_VERIFICATION") == "1"
    bank, service = create_services(
        os.environ.get("PORTAL_EPISODE_ID", "episode-container"), config,
        require_bank_verification=require_bank_verification,
    )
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
