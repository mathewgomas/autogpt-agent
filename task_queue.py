from collections import deque
from typing import Optional

class TaskQueue:
    def __init__(self):
        self._queue = deque()
        self._completed = []

    def add_task(self, task: str):
        self._queue.append(task)

    def next_task(self) -> Optional[str]:
        if self.has_tasks():
            task = self._queue.popleft()
            self._completed.append(task)
            return task
        return None

    def has_tasks(self) -> bool:
        return len(self._queue) > 0

    @property
    def completed(self) -> list[str]:
        return self._completed
