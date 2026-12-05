class InputError(ValueError):
    """Invalid user input; the message is safe to show to the user."""

    def __init__(self, message: str, status: int = 400) -> None:
        super().__init__(message)
        self.status = status
