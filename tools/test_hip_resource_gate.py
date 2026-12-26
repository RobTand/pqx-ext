"""Run with python3 -I -B tools/test_hip_resource_gate.py or pytest."""
import importlib.util
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

spec = importlib.util.spec_from_file_location("hip_resource_gate", Path(__file__).with_name("hip_resource_gate.py"))
hip = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hip)

NAME = "_Z11urtq_tile_s16UrtqLinearParams"
OTHER = "_Z11urtq_tile_m16UrtqLinearParams"
SOURCE = "hip_src/csrc/urtq/urtq_tile_hip.cuh"
OLD = f"/src/build/{SOURCE}:622:52:"
NEW = f"{SOURCE}:622:0:"
TAG = " [-Rpass-analysis=kernel-resource-usage]"
STAMP = "2026-12-25T16:49:15.8008086Z "
ROCM714 = f"""{OLD} remark: Function Name: {NAME}{TAG}
  622 | __global__ __launch_bounds__(kUrtqThreads, 2) void urtq_tile_s(UrtqLinearParams p) {{
      |                                                    ^
{OLD} note: could not determine the original source location for {SOURCE}:622:0
{OLD} remark:     TotalSGPRs: 60{TAG}
{OLD} remark:     VGPRs: 163{TAG}
{OLD} remark:     ScratchSize [bytes/lane]: 0{TAG}
{OLD} remark:     Dynamic Stack: False{TAG}
{OLD} remark:     Occupancy [waves/SIMD]: 9{TAG}
{OLD} remark:     SGPRs Spill: 0{TAG}
{OLD} remark:     VGPRs Spill: 0{TAG}
{OLD} remark:     LDS Size [bytes/block]: 17408{TAG}
"""
ROCM102 = f"""{NEW} Function Name: {NAME}
{NEW}     TotalSGPRs: 64
{NEW}     VGPRs: 158
{NEW}     ScratchSize [bytes/lane]: 48
{NEW}     Dynamic Stack: False
{NEW}     Occupancy [waves/SIMD]: 9
{NEW}     SGPRs Spill: 0
{NEW}     VGPRs Spill: 0
{NEW}     LDS Size [bytes/block]: 17408
"""
CLEAN = ROCM102.replace(": 48", ": 0")
ELF = {".name": NAME, ".vgpr_count": "158", ".sgpr_count": "64", ".group_segment_fixed_size": "17408",
       ".private_segment_fixed_size": "0", ".uses_dynamic_stack": "false", ".wavefront_size": "32",
       ".sgpr_spill_count": "0", ".vgpr_spill_count": "0"}
DIS = {NAME: {"insns": 1, "private": 0, "dup": False}}


def check(log, elf=ELF):
    return hip.gate({"gfx1100": [elf]}, {"gfx1100": DIS}, hip.parse_remarks(log), ["gfx1100"], [NAME])


class TestHipResourceGate(unittest.TestCase):
    def test_compiler_and_actions_logs(self):
        old_elf = ELF | {".vgpr_count": "163", ".sgpr_count": "60"}
        for stamp in ("", STAMP, "2026-12-25T16:49:15Z "):
            with self.subTest(stamp=stamp):
                def stamped(log):
                    return "".join(stamp + line for line in log.splitlines(keepends=True))

                self.assertEqual(check(stamped(ROCM714), old_elf), [])
                self.assertEqual(check(stamped(ROCM714.replace(TAG, "")), old_elf), [])
                self.assertEqual(check(stamped(ROCM714.replace(TAG, " [-R]")), old_elf), [])
                self.assertEqual(check(stamped(CLEAN)), [])
                self.assertEqual(hip.parse_remarks(stamped(ROCM102)), [{
                    "name": NAME, "TotalSGPRs": "64", "VGPRs": "158", "ScratchSize [bytes/lane]": "48",
                    "Dynamic Stack": "False", "Occupancy [waves/SIMD]": "9", "SGPRs Spill": "0",
                    "VGPRs Spill": "0", "LDS Size [bytes/block]": "17408"}])

    def test_four_arch_passes_bind_by_resources(self):
        arches = ["gfx1100", "gfx1151", "gfx1200", "gfx1201"]
        kernels = {a: [ELF | {".vgpr_count": v}] for a, v in zip(arches, ("158", "158", "121", "121"))}
        dis = dict.fromkeys(arches, DIS)
        rdna4 = CLEAN.replace("VGPRs: 158", "VGPRs: 121")
        good = hip.parse_remarks(rdna4 + CLEAN + rdna4 + CLEAN)
        self.assertEqual(hip.gate(kernels, dis, good, arches, [NAME]), [])
        # Each pass matches some ELF, but only two targets can accept 158 VGPRs.
        bad = hip.parse_remarks(rdna4 + CLEAN * 3)
        self.assertIn("no 1-to-1 arch binding", " ".join(hip.gate(kernels, dis, bad, arches, [NAME])))

    def test_nonzero_resources(self):
        for size in (48, 64, 80, 96, 112):
            with self.subTest(size=size):
                self.assertIn(f"remark {NAME}: ScratchSize [bytes/lane] = {size}", check(ROCM102.replace(": 48", f": {size}")))
        for key, old, new in (("VGPRs Spill", "0", "1"), ("SGPRs Spill", "0", "2"), ("Dynamic Stack", "False", "True")):
            with self.subTest(key=key):
                self.assertIn(f"remark {NAME}: {key} = {new}", check(CLEAN.replace(f"{key}: {old}", f"{key}: {new}")))

    def test_roster(self):
        extra = CLEAN.replace(NAME, OTHER)
        for log, missing, surplus in (("", [NAME], []), (CLEAN * 2, [], [NAME]),
                                     (CLEAN + extra, [], [OTHER]), (extra, [NAME], [OTHER])):
            with self.subTest(missing=missing, surplus=surplus):
                self.assertIn(f"missing {missing}, extra {surplus}", " ".join(check(log)))

    def test_missing_and_repeated_fields(self):
        for line in CLEAN.splitlines(keepends=True)[1:]:
            key = line.removeprefix(NEW).strip().split(":")[0]
            with self.subTest(key=key):
                self.assertIn(f"remark {NAME}: missing {key}", check(CLEAN.replace(line, "")))
                self.assertIn(f"remark {NAME}: duplicate {key}", check(CLEAN + line))

    def test_interleaved_zero_cannot_hide_scratch(self):
        log = ROCM102 + f"{SOURCE}:628:0:     ScratchSize [bytes/lane]: 0\n"
        errors = check(log)
        self.assertIn(f"remark {NAME}: duplicate ScratchSize [bytes/lane]", errors)
        self.assertIn(f"remark {NAME}: ScratchSize [bytes/lane] = 48", errors)

    def test_ignore_non_resource_lines(self):
        header = f"{NEW} Function Name: {OTHER}"
        marked = f"{OLD} remark: Function Name: {OTHER}{TAG}"
        for line in (f"{NEW} note: Function Name: {OTHER}", f"{NEW} warning: {marked}", f"{NEW} error: {header}",
                     f"  622 | {marked}", f"compiler emitted {header}", f"remark: Function Name: {OTHER}",
                     f"2026-12-25T16:49:15 {header}", f"note:{header}", f"{header}{TAG}",
                     f"{header} junk", f"{marked} junk", f"{marked} [-Rmore]",
                     f"{OLD} remark: Function Name: {OTHER} [-Rbad tag]", f"{NEW} VGPRs: 42 junk"):
            with self.subTest(line=line):
                self.assertEqual(check(CLEAN + line + "\n" + STAMP + line), [])
        self.assertIn(f"remark {NAME}: missing VGPRs", check(CLEAN.replace("158", "158 junk")))

    def test_elf_mismatch(self):
        for field in (".vgpr_count", ".sgpr_count", ".group_segment_fixed_size"):
            with self.subTest(field=field):
                self.assertIn("build log remark pass 0: matches no gated arch ELF metadata", check(CLEAN, ELF | {field: "1"}))

    def test_main_prints_every_error(self):
        notes = "amdhsa.kernels:\n" + "".join(f"  - .name: {n}\n" for n in hip.load_roster("urtq")[:5])
        with tempfile.TemporaryDirectory() as work:
            log, report = Path(work, "build.log"), Path(work, "gate.json")
            log.write_text("no remarks\n")
            with (patch.object(hip, "code_objects", return_value={"gfx1100": Path("a.co")}),
                  patch.object(hip, "run", side_effect=[notes, ""]), redirect_stdout(io.StringIO()) as out):
                rc = hip.main(["--so", "a.so", "--roster", "urtq", "--expected-arch", "gfx1100",
                               "--build-log", str(log), "--out", str(report)])
            errors = json.loads(report.read_text())["errors"]
        self.assertEqual(rc, 1)
        self.assertGreater(len(errors), 21)
        self.assertIn("build log remarks: 0 blocks", errors[-1])
        self.assertEqual(out.getvalue(), "HIP_GATE_FAIL " + "; ".join(errors) + "\n")


if __name__ == "__main__":
    unittest.main()
