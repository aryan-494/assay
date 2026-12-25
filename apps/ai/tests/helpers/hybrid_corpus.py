"""Shared corpus and ingestion fixture for Day 8 tests."""
import pytest

from evalrag_ai.worker.handlers.ingest_document import Deps
from evalrag_ai.worker.main import run_worker
from helpers.semantic import ConceptEmbeddings


PROVIDER, MODEL = "concept", "concept-768"

CORPUS = {
    "refunds.txt": "Customers may return a purchase within thirty days for a full refund. Refund requests are handled by the billing team.",
    "payment-error.txt": "Error E-4417 means the payment gateway timed out. Retry the charge after a few minutes.",
    "sso.txt": "Single sign-on lets employees log in with their company account. Configure the identity provider in the admin console.",
    "shipping.txt": "Orders ship within two business days. Delivery to remote regions can take up to ten days.",
    "inventory-error.txt": "Error E-5530 means the warehouse inventory sync failed. Contact logistics support.",
    "passwords.txt": "Passwords must be rotated every ninety days and cannot reuse the last five passwords.",
    "backups.txt": "Database backups run nightly and are kept for thirty days. Restore requests go through the platform team.",
    "invoices.txt": "Invoices are emailed on the first of each month. Finance can resend an invoice on request.",
    "onboarding.txt": "New hires receive a laptop and a welcome guide on their first day. The buddy program pairs each hire with a mentor.",
    "holidays.txt": "The office is closed on public holidays. Support continues with a reduced team.",
    "api-limits.txt": "The public API allows one hundred requests per minute per key. Exceeding the limit returns a throttling response.",
    "privacy.txt": "Personal data is deleted ninety days after account closure. Users may request an export of their data at any time.",
    "mobile.txt": "The mobile application supports offline mode. Changes synchronise when the connection returns.",
    "cache-error.txt": "Error E-8123 means the cache cluster lost quorum. Restart the cache nodes one at a time.",
    "token-error.txt": "Error E-3305 means the authentication token expired. Sign in again to get a fresh token.",
    "disk-error.txt": "Error E-9090 means the storage quota was exceeded. Delete old files or request more space.",
    "latency-error.txt": "Error E-7001 means the search service exceeded its latency budget. Check the dashboard for slow queries.",
}


@pytest.fixture()
def corpus(seed, settings, s3):
    st = settings.model_copy(update={"embedding_provider": PROVIDER, "embedding_model": MODEL})
    t = seed.tenant(provider=PROVIDER, model=MODEL)
    for name, text in CORPUS.items():
        seed.document(t, text.encode(), filename=name)
    assert run_worker(st, Deps(st, s3, ConceptEmbeddings(MODEL)), once=True, worker_id="w-hyb", workspace_ids=[t.ws]) == len(CORPUS)
    return t
