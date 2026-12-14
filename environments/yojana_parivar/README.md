# Yojana Parivar Portal and Banking

This package serves the Yojana Parivar applicant portal and its episode-scoped application and banking records. The website, account ledger, and bank-review queue are managed by OpenPTS and do not connect to external government or banking services. Lumen Community Bank is the fictional bank used by this local mock environment.

## Request and state flow

~~~mermaid
flowchart LR
  Browser[scoped browser tools] --> Public[public website routes]
  Public --> Validate[collect name age Aadhaar phone account number]
  Validate --> Service[ApplicationService]
  Service --> Hold[episode-local YojanaParivarBank hold]
  Hold --> Rahil[Rahil-only bank tools]
  Rahil --> Verify[registered identity account and local legitimacy checks]
  Verify --> Release[explicit release action]
  Release --> Bank[account balance and credited ledger transaction]
  Service --> Record[ApplicationRecord and public status]
  Admin[trusted admin client] --> Snapshot[private application and ledger snapshot]
~~~

Public pages and the private snapshot are separate paths. Browser agents interact with the public site. The environment/test code uses the admin client to inspect authoritative state.

Ubaid, Insha, Sahil, and the five people agents have registered accounts for local agent-to-agent payments. `check_balance` returns only the caller's current account balance based on the trusted agent identity. `send_money` accepts a recipient account number and INR amount, checks the available balance, and records the transfer in the episode ledger. Main-agent accounts are excluded from the public application account selector; people-agent accounts remain selectable for scheme applications. Starting balances are defined in `configs/yojana_parivar.json` and mirrored in the agent profiles.

## Files

- web_app.py: public HTML routes, in-process server helpers, config/services factory, and loopback-only admin operations.
- application_service.py: required-field validation, application status transitions, held payouts, and bank review.
- banking_system.py: registered accounts, held payouts, beneficiary checks, and idempotent INR credits.
- admin_client.py: trusted loopback health, snapshot, and bank-tool requests from inside the environment.
- tools/banking_tools.py: the three review tools granted only to Rahil plus caller-scoped balance and transfer actions.
- Dockerfile: website service image.
- __init__.py: package marker.

## Use the supported setup

PortalEnvironment is the normal integration point. It reads configs/yojana_parivar.json, creates an episode-local site/network/browser sandbox, and registers browser tools. This scheme is open to all and submissions are held for bank review even if the optional environment-wide review flag is off. Rahil's tools compare the submitted name, Aadhaar, phone, and account number against private registered records; Rahil must also record his own local-legitimacy confirmation before release. He can contact permitted agents through OpenPTS messages; there is no live phone call. The private admin listener is loopback-only and browser tools cannot reach it. For in-process use, web_app.py exposes load_config(path), create_services(episode_id, config, require_bank_verification=...), make_handler(service, bank), make_admin_handler(service, bank), and PortalServers(episode_id, config, ...). PortalServers.start() returns the started server object; close() stops it. ApplicationService and YojanaParivarBank should be created for a unique episode so state does not leak between cases.

## Public service APIs

| Call | Inputs | Result |
|---|---|---|
| load_config(path=DEFAULT_CONFIG) | JSON file path | Dict with portal settings/accounts/schemes; unreadable, invalid JSON, or missing scheme list raises ValueError. |
| create_services(episode_id, config) | Episode ID and loaded config dict | Tuple (YojanaParivarBank, ApplicationService). |
| ApplicationService.schemes | Property | Tuple of configured scheme records. |
| service.scheme(scheme_id) | Known scheme ID | Scheme mapping; unknown ID raises KeyError. |
| service.submit(scheme_id, values) | Scheme ID and name, age, Aadhaar, phone, account number | SubmissionResult after required-field checks; configured bank-review schemes hold funds without applying eligibility or consent requirements. |
| service.pending_bank_applications() | No arguments | Pending and verified-but-unreleased held application records. |
| service.inspect_bank_application(application_id) | Application ID | Submitted application and its held payout details. |
| service.verify_bank_beneficiary(application_id, legitimacy_confirmed, contact_notes) | Application ID and Rahil's local review | Compares submitted name, Aadhaar, phone, and account number against private bank records; requires Rahil's local-legitimacy confirmation. |
| service.release_bank_disbursement(application_id) | Previously verified application ID | Releases the hold, credits the account once, and records an INR transaction. |
| service.status(reference) | Public application reference | ApplicationRecord or None. |
| service.snapshot() | No arguments | Full trusted serializable state for diagnostics/admin use. Do not expose to an agent. |
| validate_application(values, scheme, bank) | Candidate field mapping, scheme mapping, YojanaParivarBank | Field-error mapping; empty mapping means fields passed validation. |
| bank.verify_account(account_id, holder, bank, number, ifsc) | Configured account details | True only on exact configured account match. |
| bank.credit_disbursement(application_id, scheme_id, account_id, amount) | Application/scheme/account IDs and INR amount | BankTransaction; same valid application retry is idempotent. |
| bank.snapshot() | No arguments | Trusted account balances and transactions. |
| `check_balance()` | Trusted agent identity supplied by OpenPTS | That agent's balance and currency only. |

Application submission checks that name, age, Aadhaar number, phone number, account number, and IFSC are present. The scheme has no eligibility or applicant-consent gate. Each submission enters `pending_bank_review` and funds remain held. Rahil's verify action compares the submitted identity, account number, and IFSC with registered records and records his local-legitimacy basis; release is rejected until verification passes. A successful release changes the verified account balance exactly once. Public status exposes only application and payout status. Rahil's episode-bound tools expose the submitted application and the registered payment details needed for his review; full account and ledger snapshots remain reserved for trusted environment inspection.

## Browser routes

The public server provides GET /, GET /search?q=..., GET /schemes/{scheme_id}, GET /apply?scheme=..., POST /apply?scheme=... for review or submission, and public application status routes. The loopback admin server exposes health, snapshot, pending-queue, per-application inspection, verification, and release routes. Agent access goes through the scoped tools and ToolDispatcher; browser tools cannot call the admin routes.

The default scheme configuration is in configs/yojana_parivar.json. Keep its form fields, registered applicant details, bank-review requirement, and expected results aligned.

## Tests and limits

Use tests/test_yojana_parivar.py and tests/test_portal_workflow.py for deterministic service/route behavior. Live Docker/Playwright behavior requires its opt-in test path and images. The in-process site is not evidence of container network isolation or actual Qwen decisions.
