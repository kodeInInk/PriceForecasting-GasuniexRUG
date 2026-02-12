class DateMissingError(Exception):
    def __init__(self, message: str = "Date missing in time column."):
        super().__init__(message)


class StartDateError(Exception):
    def __init__(self, message: str = "Start date is after end date."):
        super().__init__(message)


class EndDateError(Exception):
    def __init__(self, message: str = "End date is before start date."):
        super().__init__(message)


class DataRemovedWarning(Warning):
    def __init__(
        self, message: str = "Some data has been removed due to quality issues."
    ):
        super().__init__(message)


class NoValidDaysError(Exception):
    def __init__(self, message: str = "No complete days available after processing."):
        super().__init__(message)
