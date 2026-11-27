from fastapi import HTTPException

from app.core.config import settings


def resolve_user_id(claimed_user_id: str | None, authorization: str | None) -> str:
    """Return the user's id.

    dev mode:    trust the user_id sent by the client (development only).
    google mode: verify the Google ID token in 'Authorization: Bearer <token>'
                 and use its 'sub' claim as the user id.
    """
    if settings.AUTH_MODE != "google":
        if not claimed_user_id:
            raise HTTPException(400, "user_id is required in dev auth mode")
        return claimed_user_id

    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(401, "Missing Google ID token")
    token = authorization.removeprefix("Bearer ").strip()

    from google.auth.exceptions import TransportError
    from google.auth.transport import requests as google_requests
    from google.oauth2 import id_token

    try:
        info = id_token.verify_oauth2_token(
            token, google_requests.Request(), settings.GOOGLE_CLIENT_ID)
    except TransportError:
        raise HTTPException(503, "Could not reach Google to verify the token. Try again.")
    except ValueError:
        raise HTTPException(401, "Invalid Google ID token")

    user_id = info["sub"]
    if claimed_user_id and claimed_user_id != user_id:
        raise HTTPException(403, "You can only access your own profile")
    return user_id