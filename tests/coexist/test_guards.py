# mypy: disallow-untyped-defs=False, disallow-incomplete-defs=False, disallow-untyped-calls=False, disallow-untyped-decorators=False, check-untyped-defs=False
from __future__ import annotations

from personal_assistant.coexist.config import CoexistConfig
from personal_assistant.coexist.heat import HeatGuard, read_cpu_temp_c
from personal_assistant.coexist.vram import VramGuard, parse, read_vram

OUT = "822, 4096\n"


class Smi:
    def __init__(self, used: int, total: int = 4096, rc: int = 0) -> None:
        self.used, self.total, self.rc = used, total, rc

    def __call__(self, argv):
        assert argv[0] == "nvidia-smi" and "--query-gpu=memory.used,memory.total" in argv
        return self.rc, f"{self.used}, {self.total}\n"


def test_parse():
    v = parse(OUT)
    assert v and v.used_mb == 822 and v.free_mb == 3274
    assert parse("garbage") is None and parse("") is None
    assert read_vram(lambda a: (127, "")) is None


def test_load_on_gpu_when_enough_free():
    g = VramGuard(Smi(822))
    assert g.decide_load() == "gpu" and g.warning is None


def test_load_falls_back_to_cpu_under_1_5_gib_free_and_warns():
    g = VramGuard(Smi(3000))  # 1096 free
    assert g.decide_load() == "cpu"
    assert "1096" in (g.warning or "") and g.prefer_cpu


def test_no_gpu_reading_means_cpu():
    g = VramGuard(Smi(0, rc=127))
    assert g.decide_load() == "cpu" and "unreadable" in (g.warning or "")


def test_release_when_loaded_and_free_drops_under_400():
    g = VramGuard(Smi(3800))  # 296 free
    assert g.poll(on_gpu=True) == "release" and g.prefer_cpu
    assert VramGuard(Smi(3500)).poll(on_gpu=True) is None  # 596 free: keep it


def test_hysteresis_no_thrash():
    smi = Smi(3800)
    g = VramGuard(smi)
    assert g.poll(on_gpu=True) == "release"
    # another tool frees memory: 1700 free is above the 1500 minimum but under min+margin: stay on CPU
    smi.used = 4096 - 1700
    for _ in range(10):
        assert g.poll(on_gpu=False) is None
    assert g.decide_load() == "cpu"
    # plenty free (>= 2000) must hold for 5 polls before a promotion is offered
    smi.used = 4096 - 2500
    results = [g.poll(on_gpu=False) for _ in range(5)]
    assert results == [None, None, None, None, "promote"]
    assert g.decide_load() == "gpu" and not g.prefer_cpu


def test_a_dip_resets_the_promotion_counter():
    smi = Smi(1000)
    g = VramGuard(smi)
    g.prefer_cpu = True
    for _ in range(4):
        g.poll(on_gpu=False)
    smi.used = 3500
    g.poll(on_gpu=False)
    smi.used = 1000
    assert [g.poll(on_gpu=False) for _ in range(4)] == [None] * 4


def test_config_validation_keeps_sane_values():
    c = CoexistConfig.from_dict(
        {"min_free_vram_mb": 1000, "release_vram_mb": 2000, "heat_pause_c": 70, "heat_resume_c": 75}
    )
    assert (c.min_free_vram_mb, c.release_vram_mb) == (1500, 400)
    assert (c.heat_pause_c, c.heat_resume_c) == (92.0, 80.0)  # default 92 C
    assert CoexistConfig.from_dict({"yield_to": ["Foo"]}).yield_to == ("foo",)
    assert CoexistConfig.from_dict({"yield_to": "bad"}).yield_to == ("vocalinux", "jarvis")
    assert CoexistConfig.from_dict(None) == CoexistConfig()


def test_heat_hysteresis():
    temps = iter([70, 87, 89, 85, 82, 79, 90, None, 60])
    g = HeatGuard(lambda: next(temps), pause_c=88, resume_c=80)
    evs = [g.update() for _ in range(9)]
    assert evs == [None, None, "pause", None, None, "resume", "pause", None, "resume"]


def test_heat_sensor_error_never_pauses():
    def boom():
        raise OSError

    g = HeatGuard(boom)
    assert g.update() is None and not g.paused


def test_read_cpu_temp_from_k10temp(tmp_path):
    for i, (name, val) in enumerate([("acpitz", 99000), ("k10temp", 84250)]):
        d = tmp_path / f"hwmon{i}"
        d.mkdir()
        (d / "name").write_text(name + "\n")
        (d / "temp1_input").write_text(f"{val}\n")
    assert read_cpu_temp_c(tmp_path) == 84.25
    assert read_cpu_temp_c(tmp_path / "missing") is None
