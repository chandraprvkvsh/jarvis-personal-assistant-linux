"""Every sentence template of the digest and of the held-nudge line, in one place so a lint test can scan them all.

Plain English for speaking (no markdown, no abbreviations a speaker would trip on). Facts only: what is on today, never
what was not done. No counters of days, no comparison with how the user "should" be doing.
"""

from __future__ import annotations

GREETING_MORNING = "Good morning."
GREETING_OTHER = "Here is your digest."
EMPTY_MORNING = "Good morning, your day looks clear."
EMPTY_OTHER = "Your day looks clear."
TASKS_ONE = "Your top task today is {items}."
TASKS_MANY = "Your top {n} tasks today are {items}."
REMINDERS = "Reminders today: {items}."
CALENDAR = "On your calendar: {items}."
RITUALS = "Due today: {items}."
BALANCE = "Balance this week: {items}."
PIPELINE = "In the pipeline: {item}."
FINISHED = "Yesterday you finished {count}."
HELD = "Held for this digest: {items}."
MORE = "and {n} more"
AT = "{title} at {time}"
# the same facts as counts only, for guests, speakers and anywhere names may not be shown
GENERIC_HAVE = "You have {items} today."
HELD_OVERNIGHT_ONE = "One item was held overnight."
HELD_OVERNIGHT_MANY = "{n} items were held overnight."
# the digest's line from last night's evening review: the user's own words, nothing added
CARRY_OVER = "From last night: {text}."
# evening review: facts are counts, questions are open, nothing counts days or compares
EVENING_PROMPT = "Your evening review is ready: a short summary of the day and three questions."
EVENING_Q_WELL = "What went well today?"
EVENING_Q_OPEN = "What is still open, and where does it go tomorrow?"
EVENING_Q_LETGO = "What is one thing you can let go of tonight?"
EVENING_LITTLE_DATA = "I have little data for today from my sources."
EVENING_TOP3 = (
    "Optional: name up to three things for tomorrow and I will suggest them as tasks for you to confirm."
)
