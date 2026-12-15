"""Prosody controls: speed, pitch, volume and duration."""

from __future__ import annotations

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Prosody:
    speed: float = 1.0
    pitch_st: float = 0.0
    volume_db: float = 0.0
    energy: float = 1.0
    duration_scale: float = 1.0

    def merged(self, other: "Prosody") -> "Prosody":
        return Prosody(
            speed=self.speed * other.speed,
            pitch_st=self.pitch_st + other.pitch_st,
            volume_db=self.volume_db + other.volume_db,
            energy=self.energy * other.energy,
            duration_scale=self.duration_scale * other.duration_scale,
        )

    def clamped(self) -> "Prosody":
        return replace(
            self,
            speed=min(2.0, max(0.5, self.speed)),
            pitch_st=min(12.0, max(-12.0, self.pitch_st)),
            volume_db=min(12.0, max(-24.0, self.volume_db)),
            energy=min(2.0, max(0.1, self.energy)),
            duration_scale=min(2.0, max(0.5, self.duration_scale)),
        )

    def to_dict(self) -> dict[str, float]:
        return {
            "speed": self.speed,
            "pitch_st": self.pitch_st,
            "volume_db": self.volume_db,
            "energy": self.energy,
            "duration_scale": self.duration_scale,
        }
