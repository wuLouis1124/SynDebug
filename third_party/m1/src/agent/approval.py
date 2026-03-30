import os
from autogen_agentchat.agents import ApprovalRequest, ApprovalResponse


def _mode() -> str:
    """
    Approval mode:
    - auto   (default): always approve without prompting.
    - prompt: ask interactively (legacy behavior).
    - deny  : always deny.
    """
    return str(os.environ.get("M1_CODE_APPROVAL", "auto")).strip().lower()


def approval_func(request: ApprovalRequest) -> ApprovalResponse:
    mode = _mode()

    if mode == "deny":
        return ApprovalResponse(approved=False, reason="Denied by M1_CODE_APPROVAL=deny")

    if mode == "prompt":
        print(f"\n=== Code to execute ===\n{request.code}\n")
        user_input = input("Approve code execution? (y/n): ").strip().lower()
        approved = user_input == "y"
        return ApprovalResponse(
            approved=approved,
            reason="User approved" if approved else "User denied",
        )

    # Default: non-interactive auto approve.
    return ApprovalResponse(approved=True, reason="Auto-approved (M1_CODE_APPROVAL=auto)")
