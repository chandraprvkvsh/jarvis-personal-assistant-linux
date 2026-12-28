"""Dynamic VRAM guard for the GPU speech models (the card is shared with Vocalinux's ~0.8 GB model).

`read_vram` asks nvidia-smi through a swappable runner. `VramGuard`:
- at load (`decide_load`): free below `min_free_mb` -> CPU, with a warning, and stay on CPU until free VRAM has been
  back above `min_free_mb + margin` for `promote_polls` polls (hysteresis: no reload thrash while another tool loads
  and unloads its model);
- while a GPU model is loaded (`poll`): free below `release_mb` -> "release" (drop the GPU model and reload on CPU
  instead of running into an out-of-memory error).
"""

from __future__ import annotations

from dataclasses import dataclass

from personal_assistant.coexist.runner import Runner, default_runner

QUERY = ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"]


@dataclass(frozen=True)
class Vram:
    used_mb: int
    total_mb: int

    @property
    def free_mb(self) -> int:
        return max(0, self.total_mb - self.used_mb)


def parse(out: str) -> Vram | None:
    try:
        used, total = [int(x.strip().split()[0]) for x in out.strip().splitlines()[0].split(",")[:2]]
    except (ValueError, IndexError):
        return None
    return Vram(used, total) if total > 0 else None


def read_vram(run: Runner = default_runner) -> Vram | None:
    rc, out = run(QUERY)
    return parse(out) if rc == 0 else None


class VramGuard:
    def __init__(
        self,
        run: Runner = default_runner,
        *,
        min_free_mb: int = 1500,
        release_mb: int = 400,
        margin_mb: int = 500,
        promote_polls: int = 5,
    ) -> None:
        self._run = run
        self.min_free_mb, self.release_mb = min_free_mb, release_mb
        self.margin_mb, self.promote_polls = margin_mb, promote_polls
        self.prefer_cpu = False
        self._good = 0
        self.last: Vram | None = None
        self.warning: str | None = None

    def decide_load(self) -> str:
        """'gpu' or 'cpu' for the next model load. No NVIDIA GPU or no reading -> 'gpu' is not claimed: 'cpu'."""
        v = self.last = read_vram(self._run)
        if v is None:
            self.warning = "GPU memory unreadable; using the CPU for speech models"
            return "cpu"
        if self.prefer_cpu:
            if v.free_mb >= self.min_free_mb + self.margin_mb and self._good >= self.promote_polls:
                self.prefer_cpu, self.warning = False, None
            else:
                self.warning = f"staying on CPU: {v.free_mb} MiB GPU memory free"
                return "cpu"
        if v.free_mb < self.min_free_mb:
            self.prefer_cpu = True
            self._good = 0
            self.warning = (
                f"only {v.free_mb} MiB GPU memory free (need {self.min_free_mb}); speech models use the CPU"
            )
            return "cpu"
        self.warning = None
        return "gpu"

    def note_gpu_failure(self) -> None:
        """A GPU call failed between two polls: the next loads use the CPU until memory has been free for a while."""
        self.prefer_cpu, self._good = True, 0

    def poll(self, *, on_gpu: bool) -> str | None:
        """Periodic check (every 60 s while idle). 'release' when a loaded GPU model should be dropped now."""
        v = self.last = read_vram(self._run)
        if v is None:
            return None
        if on_gpu:
            if v.free_mb < self.release_mb:
                self.prefer_cpu, self._good = True, 0
                self.warning = (
                    f"GPU memory almost full ({v.free_mb} MiB free); moving speech models to the CPU"
                )
                return "release"
            return None
        if self.prefer_cpu:
            self._good = self._good + 1 if v.free_mb >= self.min_free_mb + self.margin_mb else 0
            if self._good >= self.promote_polls:
                return "promote"  # the caller may reload on the GPU; decide_load re-checks
        return None
