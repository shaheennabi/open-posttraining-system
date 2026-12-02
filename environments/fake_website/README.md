# Fake website: fictional benefits portal and SIM bank

This package implements a synthetic public-benefits site and its trusted application/payment state. It provides a repeatable browser task using fictional names, schemes, and accounts; it does not connect to a real government service or bank.

## Request and state flow

~~~mermaid
flowchart LR
  Browser[scoped browser tools] --> Public[public website routes]
  Public --> Validate[application field and consent validation]
  Validate --> Service[ApplicationService]
  Service --> Eligibility[configured scheme eligibility]
  Eligibility --> Bank[episode-local MockBank]
  Service --> Record[ApplicationRecord and public status]
  Admin[trusted admin client] --> Snapshot[private application and ledger snapshot]
~~~

Public pages and the private snapshot are separate paths. Browser agents interact with the public site. The environment/test code uses the admin client to inspect authoritative state.

## Files

- web_app.py: public HTML routes, in-process server helpers, config/services factory, loopback admin endpoint.
- application_service.py: scheme validation, application status transitions, eligibility, and submission.
- mock_bank.py: synthetic account lookup and idempotent SIM credits.
- admin_client.py: trusted loopback /health or /snapshot request from inside the environment.
- Dockerfile: website service image.
- __init__.py: package marker.

## Use the supported setup

PortalEnvironment is the normal integration point. It reads configs/fake_government_portal.json, creates an episode-local site/network/browser sandbox, and registers browser tools. For in-process tests, web_app.py exposes load_config(path), create_services(episode_id, config), make_handler(service, bank), make_admin_handler(service, bank), and PortalServers(episode_id, config, ...). PortalServers.start() returns the started server object; close() stops it. ApplicationService and MockBank should be created for a unique test episode so state does not leak between cases.

## Public service APIs

| Call | Inputs | Result |
|---|---|---|
| load_config(path=DEFAULT_CONFIG) | JSON file path | Dict with portal settings/accounts/schemes; unreadable, invalid JSON, or missing scheme list raises ValueError. |
| create_services(episode_id, config) | Episode ID and loaded config dict | Tuple (MockBank, ApplicationService). |
| ApplicationService.schemes | Property | Tuple of configured fictional scheme records. |
| service.scheme(scheme_id) | Known scheme ID | Scheme mapping; unknown ID raises KeyError. |
| service.submit(scheme_id, values) | Scheme ID and applicant field mapping | SubmissionResult after validation and eligibility; approval may create one synthetic credit. |
| service.status(reference) | Public application reference | ApplicationRecord or None. |
| service.snapshot() | No arguments | Full trusted serializable state for diagnostics/admin use. Do not expose to an agent. |
| validate_application(values, scheme, bank) | Candidate field mapping, scheme mapping, MockBank | Field-error mapping; empty mapping means fields passed validation. |
| bank.verify_account(account_id, holder, bank, number, ifsc) | All configured synthetic account identifiers | True only on exact configured account match. |
| bank.credit_disbursement(application_id, scheme_id, account_id, amount) | Application/scheme/account IDs and integer SIM amount | BankTransaction; same valid application retry is idempotent. |
| bank.snapshot() | No arguments | Trusted account balances and transactions. |

Application submission validates required data and explicit applicant consent, then applies the scheme's eligibility rules. Public status exposes a limited result; full records and ledger state are reserved for trusted inspection.

## Browser routes

The public server provides GET /, GET /search?q=..., GET /schemes/{scheme_id}, GET /apply?scheme=..., POST /apply?scheme=... for review or submission, and public application status routes. The loopback admin server exposes health and snapshot routes and is not intended for browser tools.

The current default scheme/config is fictional and should be edited as a linked set: form fields, validation rules, eligibility, configured test accounts, and expected results. Keep synthetic data only.

## Tests and limits

Use tests/test_fake_website.py and tests/test_portal_workflow.py for deterministic service/route behavior. Live Docker/Playwright behavior requires its opt-in test path and images. The in-process site is not evidence of container network isolation or actual Qwen decisions.
