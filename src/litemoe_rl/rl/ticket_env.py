"""Small offline tool environment with observable state and counterfactual pairs."""

from dataclasses import dataclass
from random import Random

ACTIONS = "ABCDEF"
HORIZON = 4


@dataclass(frozen=True)
class TicketTask:
    prices: tuple[int, int, int]
    seats: tuple[int, int, int]
    need: int
    visible: bool

    def __post_init__(self):
        if len(self.prices) != 3 or len(self.seats) != 3 or not 2 <= self.need <= 5:
            raise ValueError("Expected three offers and a party of two to five")
        if len(set(self.prices)) != 3 or not all(10 <= p <= 99 for p in self.prices):
            raise ValueError("Prices must be distinct two-digit integers")
        if max(self.seats) < self.need or not all(1 <= s <= 9 for s in self.seats):
            raise ValueError("Invalid capacity or no feasible offer")

    @property
    def answer(self):
        return min((i for i in range(3) if self.seats[i] >= self.need), key=self.prices.__getitem__)

    def prompt(self, variant=False):
        title = "Buy the lowest-priced feasible option." if variant else "Book the cheapest available option."
        table = " ".join(
            f"{name}={self.prices[i] if self.visible else 0:02d}/{self.seats[i] if self.visible else 0}"
            for i, name in enumerate(ACTIONS[:3])
        )
        return (
            f"{title} Need at least {self.need} seats. Table is price/seats. 00/0 means unknown.\n{table}\n"
            "Send A, B or C to check that option. Send D to book A, E to book B or F to book C. "
            "Only four actions. Check unknown options before booking. Skip checks if all prices are known.\nAction:"
        )

    def observation(self, index):
        if not 0 <= index < 3:
            raise ValueError("A lookup requires A, B or C")
        return f"\nTool {ACTIONS[index]}: price {self.prices[index]:02d}, seats {self.seats[index]}.\nAction:"

    def expert(self):
        checks = [] if self.visible else [0, 1, 2]
        return checks + [3 + self.answer]

    def rotate(self, offset: int):
        """Relabel slots by rotating complete (price, seats) offers together."""
        k = offset % 3
        return TicketTask(self.prices[k:] + self.prices[:k], self.seats[k:] + self.seats[:k], self.need, self.visible)


def task_pairs(seed: int, n: int) -> list[TicketTask]:
    """Neighboring tasks differ only in the prices of the two best feasible options."""
    if n <= 0 or n % 2:
        raise ValueError("Use a positive even number of tasks")
    rng = Random(seed)
    tasks = []
    while len(tasks) < n:
        need = rng.randint(2, 5)
        seats = tuple(rng.randint(1, 7) for _ in range(3))
        prices = rng.sample(range(10, 100), 3)
        valid = sorted((i for i in range(3) if seats[i] >= need), key=prices.__getitem__)
        if len(valid) < 2:
            continue
        visible = len(tasks) % 8 == 6
        tasks.append(TicketTask(tuple(prices), seats, need, visible))
        i, j = valid[:2]
        prices[i], prices[j] = prices[j], prices[i]
        tasks.append(TicketTask(tuple(prices), seats, need, visible))
    return tasks


@dataclass
class Episode:
    task: TicketTask
    done: bool = False
    correct: bool = False
    calls: int = 0
    checked: int = 0
    repeats: int = 0
    submitted: int | None = None

    def step(self, action: int):
        if self.done or action not in range(len(ACTIONS)):
            raise ValueError("Invalid action or terminated episode")
        if action >= 3:
            self.done = True
            self.submitted = action - 3
            self.correct = self.submitted == self.task.answer
            return None
        self.calls += 1
        self.repeats += int(bool(self.checked & (1 << action)))
        self.checked |= 1 << action
        self.done = self.calls >= HORIZON
        return self.task.observation(action)

    @property
    def reward(self):
        if not self.done:
            raise ValueError("No terminal reward yet")
        return float(self.correct)


def evaluation(tasks: list[TicketTask], actions: list[list[int]]) -> dict:
    if len(tasks) != len(actions) or not tasks or len(tasks) % 2:
        raise ValueError("Need paired evaluation trajectories")
    episodes = []
    for task, sequence in zip(tasks, actions, strict=True):
        ep = Episode(task)
        for action in sequence:
            ep.step(action)
        if not ep.done:
            raise ValueError("Unterminated evaluation trajectory")
        episodes.append(ep)
    pairs = []
    for x, y in zip(episodes[::2], episodes[1::2], strict=True):
        if x.task.visible != y.task.visible or x.task.answer == y.task.answer:
            raise ValueError("Counterfactual pair must change the optimal action")
        if not x.task.visible:
            if x.task.prompt() != y.task.prompt():
                raise ValueError("Hidden counterfactual pairs must share a prompt")
            pairs.append(x.correct and y.correct)
    hidden = [e for e in episodes if not e.task.visible]
    visible = [e for e in episodes if e.task.visible]
    return {
        "tasks": len(tasks),
        "hits": sum(e.correct for e in episodes),
        "hidden": len(hidden),
        "hidden_hits": sum(e.correct for e in hidden),
        "visible": len(visible),
        "visible_hits": sum(e.correct for e in visible),
        "both_correct": sum(pairs),
        "hidden_pairs": len(pairs),
        "hidden_all_checked": sum(e.checked == 7 for e in hidden),
        "visible_no_call": sum(e.calls == 0 for e in visible),
        "timeouts": sum(e.submitted is None for e in episodes),
        "repeated_calls": sum(e.repeats for e in episodes),
        "calls": sum(e.calls for e in episodes),
        "actions": ["".join(ACTIONS[i] for i in seq) for seq in actions],
    }
