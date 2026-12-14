import psycopg2
from adsl_core.config import get_settings


def get_connection(bank_name):
    """
    Returns a psycopg2 connection for the specified bank database
    using unified adsl_core configuration.
    bank_name should be one of: 'SBI', 'AXIS', 'IOB', 'CENTRAL'
    """
    dsn = get_settings().bank_dsn(bank_name)
    return psycopg2.connect(dsn)
