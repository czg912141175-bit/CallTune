class ApprovalServiceError(Exception):
    pass


class ApprovalAccessDenied(ApprovalServiceError):
    pass


class ApprovalService:
    """
    Local approval service.

    The actor identity must be injected by the trusted host.
    Only configured independent approvers can access this service.

    Approval and rejection never execute real tools.
    """

    def __init__(self, ledger, actor_id):
        if not isinstance(actor_id, str) or not actor_id.strip():
            raise ValueError("Invalid approval actor")

        if not callable(getattr(ledger, "approve", None)):
            raise TypeError("Invalid approval ledger")

        self.ledger = ledger
        self.actor_id = actor_id.strip()

        approvers = getattr(ledger, "approver_ids", None)

        if approvers is None:
            raise ApprovalAccessDenied(
                "Approver allowlist unavailable"
            )

        if self.actor_id not in approvers:
            raise ApprovalAccessDenied(
                "Actor is not an authorized approver"
            )

    @staticmethod
    def _result(operation, **kwargs):
        return {
            "operation": operation,
            **kwargs,
            "executed": False,
        }

    def list_pending(self, limit=100):
        records = self.ledger.list_pending(limit=limit)

        return self._result(
            "list_pending",
            count=len(records),
            requests=records,
        )

    def get_request(self, request_id):
        record = self.ledger.get_request(request_id)

        return self._result(
            "get_request",
            request=record,
        )

    def list_events(self, request_id):
        # Verify that the requested record exists.
        self.ledger.get_request(request_id)

        events = self.ledger.list_events(request_id)

        return self._result(
            "list_events",
            request_id=request_id,
            count=len(events),
            events=events,
        )

    def approve(self, request_id, comment=None):
        record = self.ledger.approve(
            request_id=request_id,
            approver_id=self.actor_id,
            comment=comment,
        )

        return self._result(
            "approve",
            request=record,
            execution_status="not_executed",
        )

    def reject(self, request_id, comment=None):
        record = self.ledger.reject(
            request_id=request_id,
            approver_id=self.actor_id,
            comment=comment,
        )

        return self._result(
            "reject",
            request=record,
            execution_status="not_executed",
        )
