"""Simulation reference for the two directional gates, 20 ms per call."""

from dataclasses import dataclass


@dataclass
class Switch:
    owner: str = "SC"
    age: int = 0
    votes: int = 0
    lock: int = 0
    needs_center: bool = False

    def tick(self, take, back, centered):
        self.age += 1
        if self.owner == "SR":
            self.votes = self.votes + 1 if self.age >= 10 and back >= 0.60 else 0
            if self.votes >= 5:
                self.owner = "SC"
                self.age = self.votes = 0
                self.lock = 25
                self.needs_center = True
                return "return"
            return "timeout" if self.age >= 300 else "recover"
        self.votes = self.votes + 1 if take >= 0.42 else 0
        if self.votes >= 3:
            self.owner = "SR"
            self.age = self.votes = self.lock = 0
            self.needs_center = True
            return "take"
        if self.lock:
            self.lock -= 1
        if self.lock:
            return "hold"
        if self.needs_center:
            if centered:
                self.needs_center = False
            return "hold"
        return "walk"
