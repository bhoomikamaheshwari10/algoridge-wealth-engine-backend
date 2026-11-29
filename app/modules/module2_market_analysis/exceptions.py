"""Custom errors for Module 2.

Each error carries an HTTP status code so the API can return a clear,
safe message to the client (never a Python traceback).
"""


class MarketDataError(Exception):
    status_code = 500
    error_code = "market_data_error"

    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


class InvalidRequestError(MarketDataError):
    status_code = 422
    error_code = "invalid_request"


class UnsupportedAssetTypeError(MarketDataError):
    status_code = 501
    error_code = "unsupported_asset_type"


class InstrumentNotFoundError(MarketDataError):
    status_code = 404
    error_code = "instrument_not_found"


class DataUnavailableError(MarketDataError):
    """Provider answered, but there is no usable data for this request."""
    status_code = 404
    error_code = "data_unavailable"


class InsufficientDataError(MarketDataError):
    status_code = 422
    error_code = "insufficient_data"


class ProviderTimeoutError(MarketDataError):
    status_code = 504
    error_code = "provider_timeout"


class ProviderRateLimitError(MarketDataError):
    status_code = 429
    error_code = "provider_rate_limited"


class ProviderError(MarketDataError):
    status_code = 502
    error_code = "provider_error"