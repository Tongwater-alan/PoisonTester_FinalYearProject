from datetime import datetime
from uuid import uuid4


def make_run_id() -> str:
    timestamp = datetime.now().strftime("%Y-%m-%d_%H%M%S_%f")
    return f"{timestamp}_{uuid4().hex[:8]}"