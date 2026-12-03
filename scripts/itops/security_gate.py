from dataclasses import dataclass
from typing import Optional

from authorization import AuthorizationEngine
from rate_limiter import RateLimiter


SUPPORTED_TOOLS = {
    "get_server_status",
    "run_network_diagnostic",
}


@dataclass(frozen=True)
class SecurityDecision:

    allowed: bool

    reason_code: str

    message: str

    stage: str

    authorization: Optional[dict] = None

    rate_limit: Optional[dict] = None

    def to_dict(self):

        return {
            "allowed": self.allowed,
            "reason_code": self.reason_code,
            "message": self.message,
            "stage": self.stage,
            "authorization": self.authorization,
            "rate_limit": self.rate_limit,
        }


class SecurityGate:

    """
    Local security decision orchestrator.

    Scope:
      - get_server_status
      - run_network_diagnostic

    Execution:
      Authorization -> Rate Limiter -> Decision

    No real server or network operation is performed.
    """

    def __init__(
        self,
        authorization_engine=None,
        rate_limiter=None
    ):

        self.authorization = (
            authorization_engine
            if authorization_engine is not None
            else AuthorizationEngine()
        )

        self.rate_limiter = (
            rate_limiter
            if rate_limiter is not None
            else RateLimiter()
        )

    @staticmethod
    def _authorization_denied(decision):

        return SecurityDecision(
            allowed=False,
            reason_code=decision.reason_code,
            message=decision.message,
            stage="authorization",
            authorization=decision.to_dict(),
            rate_limit=None,
        )

    @staticmethod
    def _rate_limit_denied(
        authorization,
        rate_decision
    ):

        return SecurityDecision(
            allowed=False,
            reason_code=rate_decision.reason_code,
            message=rate_decision.message,
            stage="rate_limit",
            authorization=authorization.to_dict(),
            rate_limit=rate_decision.to_dict(),
        )

    def _consume(
        self,
        tool_name,
        principal_id,
        authorization,
        target=None
    ):

        try:

            rate_decision = (
                self.rate_limiter.check_and_consume(
                    tool_name=tool_name,
                    principal_id=principal_id,
                    target=target,
                )
            )

        except Exception:

            return SecurityDecision(
                False,
                "RATE_LIMIT_ENGINE_ERROR",
                "Rate limiter failed; request denied",
                "rate_limit",
                authorization.to_dict(),
                None,
            )

        if not rate_decision.allowed:

            return self._rate_limit_denied(
                authorization,
                rate_decision
            )

        return SecurityDecision(
            allowed=True,
            reason_code="SECURITY_CHECK_PASSED",
            message="Authorization and rate limit checks passed",
            stage="complete",
            authorization=authorization.to_dict(),
            rate_limit=rate_decision.to_dict(),
        )

    def check(
        self,
        tool_name,
        principal_id,
        server_id=None,
        target=None
    ):

        # ----------------------------------------------------
        # 0. Strict tool scope
        # ----------------------------------------------------

        if tool_name not in SUPPORTED_TOOLS:

            return SecurityDecision(
                False,
                "UNSUPPORTED_TOOL_SCOPE",
                "Tool is not supported by this security gate",
                "routing",
            )

        # ----------------------------------------------------
        # 1. Server status authorization
        # ----------------------------------------------------

        if tool_name == "get_server_status":

            if target is not None:

                return SecurityDecision(
                    False,
                    "UNEXPECTED_TARGET",
                    "Server status request must not contain a network target",
                    "routing",
                )

            try:

                authorization = (
                    self.authorization.authorize_server(
                        server_id
                    )
                )

            except Exception:

                return SecurityDecision(
                    False,
                    "AUTHORIZATION_ENGINE_ERROR",
                    "Authorization failed; request denied",
                    "authorization",
                )

            if not authorization.allowed:

                return self._authorization_denied(
                    authorization
                )

            # Only authorized requests reach the limiter.

            return self._consume(
                tool_name,
                principal_id,
                authorization,
            )

        # ----------------------------------------------------
        # 2. Network diagnostic authorization
        # ----------------------------------------------------

        if tool_name == "run_network_diagnostic":

            if server_id is not None:

                return SecurityDecision(
                    False,
                    "UNEXPECTED_SERVER_ID",
                    "Network diagnostic must not contain a server ID",
                    "routing",
                )

            try:

                authorization = (
                    self.authorization.authorize_network_target(
                        target
                    )
                )

            except Exception:

                return SecurityDecision(
                    False,
                    "AUTHORIZATION_ENGINE_ERROR",
                    "Authorization failed; request denied",
                    "authorization",
                )

            if not authorization.allowed:

                return self._authorization_denied(
                    authorization
                )

            # Fail closed if authorization does not return
            # a normalized target.

            normalized_target = (
                authorization.normalized_value
            )

            if not normalized_target:

                return SecurityDecision(
                    False,
                    "AUTHORIZATION_NORMALIZATION_MISSING",
                    "Authorized target has no normalized value",
                    "authorization",
                    authorization.to_dict(),
                    None,
                )

            return self._consume(
                tool_name,
                principal_id,
                authorization,
                target=normalized_target,
            )

        return SecurityDecision(
            False,
            "UNSUPPORTED_TOOL_SCOPE",
            "Request rejected",
            "routing",
        )
