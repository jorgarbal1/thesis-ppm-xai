import enum


@enum.unique
class Task(enum.Enum):
    NEXT_ACTIVITY = "next_activity"
    REMAINING_TIME = "remaining_time"
