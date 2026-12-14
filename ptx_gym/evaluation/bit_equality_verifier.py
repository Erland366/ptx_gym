"""Verify a candidate kernel in a subprocess with a timeout, and summarize the result.

    python -m ptx_gym.evaluation.bit_equality_verifier --kernel K --capture captures/a100-ref-1 \
        [--candidate kernel.llir] [--dump-native dir] [--timeout 600]

Without --candidate it scores native AMD Triton, which is the agent's starting point;
--dump-native also saves that native kernel's .llir and .amdgcn.
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

from ptx_gym.evaluation.base import BaseCandidateEvaluator

STAGES = ("ptx", "llir", "amdgcn")


@dataclass(frozen=True)
class KernelCode:
    """A candidate kernel's text at one compiler stage."""

    text: str
    stage: str

    def __post_init__(self):
        if self.stage not in STAGES:
            raise ValueError(f"stage must be one of {STAGES}, got {self.stage!r}.")
        if not self.text.strip():
            raise ValueError("Candidate kernel code is empty.")


@dataclass(frozen=True)
class BitEqualityResult:
    """A verifier report: exact only when every output byte matches the capture."""

    report: dict

    @property
    def passed(self):
        return self.report.get("status") == "ok" and bool(self.report.get("exact"))

    @property
    def latency_ms(self):
        return self.report.get("latency_ms")

    def to_llm(self):
        return summary(self.report)

    def to_dict(self):
        return self.report


class BitEqualityEvaluator(BaseCandidateEvaluator):
    """Compares a candidate's output bytes with a stored reference capture.

    The candidate runs in a subprocess (ptx_gym.evaluation.bit_equality) with a
    timeout, so a crash or hang cannot take the caller down.
    """

    def __init__(self, operator_cls, *, capture, config=None, timeout=600):
        super().__init__(operator_cls, operator=operator_cls(config))
        self.capture = Path(capture).resolve()
        self.config = config
        self.timeout = timeout

    def evaluate(self, payload, *, quick=False):
        if not isinstance(payload, KernelCode):
            raise TypeError("payload must be a KernelCode instance.")
        with tempfile.TemporaryDirectory(prefix="ptx_gym_candidate_") as directory:
            path = Path(directory) / f"candidate.{payload.stage}"
            path.write_text(payload.text)
            return BitEqualityResult(self.score_file(path, quick=quick))

    def score_file(self, candidate=None, *, quick=False, dump_native=None):
        """Score a candidate file, or native Triton when candidate is None."""
        return verify(
            self.kernel_name, self.capture, candidate, self.config,
            dump_native, self.timeout, quick,
        )  # fmt: skip


def verify(
    kernel,
    capture,
    candidate=None,
    config=None,
    dump_native=None,
    timeout=600,
    quick=False,
):
    capture = Path(capture).resolve()
    candidate = None if candidate is None else Path(candidate).resolve()
    with tempfile.TemporaryDirectory(prefix="ptx_gym_verify_") as directory:
        out = Path(directory) / "report.json"
        command = [
            sys.executable, "-m", "ptx_gym.evaluation.bit_equality",
            "--kernel", kernel, "--capture", str(capture), "--out", str(out),
        ]  # fmt: skip
        if candidate is not None:
            command += ["--candidate", str(candidate)]
        if config is not None:
            command += ["--config", json.dumps(config)]
        if dump_native is not None:
            command += ["--dump-native", str(dump_native)]
        if quick:
            command.append("--quick")
        # The child imports ptx_gym exactly as this process found it.
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
        try:
            completed = subprocess.run(
                command, env=env, capture_output=True, text=True,
                timeout=timeout, check=False,
            )  # fmt: skip
        except subprocess.TimeoutExpired:
            return {"status": "timeout", "error": f"No result within {timeout} s."}
        if not out.exists():
            return {
                "status": "crashed",
                "error": f"Exit code {completed.returncode}.",
                "stderr": without_noise(completed.stderr)[-4000:],
            }
        return json.loads(out.read_text())


def without_noise(text):
    """Drop libdrm's warning about a missing GPU names file, which carries no signal."""
    return "\n".join(line for line in text.splitlines() if "amdgpu.ids" not in line)


def visible_line(visible):
    return (
        f"visible: {visible['exact_inputs']}/{visible['inputs']} inputs exact, "
        f"{visible['bit_equal_fraction']:.4%} of values bit-equal, "
        f"{visible['within_1_step_fraction']:.4%} within 1 step, "
        f"max {visible['max_steps']} steps"
    )


def summary(report):
    if report["status"] != "ok":
        detail = report.get("traceback") or report.get("stderr") or ""
        tail = "\n".join(detail.strip().splitlines()[-6:])
        return f"{report['status']}: {report.get('error')}\n{tail}".rstrip()
    if report.get("quick"):
        return f"quick check, not a verification | {visible_line(report['visible'])}"
    line = (
        f"exact={report['exact']} repeats={report['repeats']} "
        f"sealed_all_equal={report['sealed_all_equal']} | "
        f"{visible_line(report['visible'])}"
    )
    if "latency_ms" in report:
        line += f" | latency {report['latency_ms']:.4f} ms"
    return line


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernel", required=True)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--config", type=json.loads)
    parser.add_argument("--dump-native", type=Path)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    report = verify(
        args.kernel,
        args.capture.resolve(),
        args.candidate.resolve() if args.candidate else None,
        args.config,
        args.dump_native.resolve() if args.dump_native else None,
        args.timeout,
        args.quick,
    )
    print(json.dumps(report, indent=2) if args.json else summary(report))
    return 0 if report["status"] == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
