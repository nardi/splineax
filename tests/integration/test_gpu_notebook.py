"""Runs the GPU notebook's code on CPU, against the fake cuDSS.

`notebooks/colab_gpu_tests.ipynb` can only run for real on a CUDA machine, so a mistake
in its code, like a stale name after a refactor, would otherwise only show up on the
next manual Colab run. These tests pull the code cells out of the notebook and run the
sanity check in-process, with the platform reported as a GPU and `spineax.cudss`
replaced by the fake from `fake_cudss.py`. That checks everything the cell asserts about
`splineax`: which solver `AutoSparseLinearSolver` picks, and that a solve through it is
correct. It cannot check the real CUDA stack, which is what the cell does on a GPU.

The tests also run the functions of the coverage report cell on a small module.
"""

import ast
import json
import runpy
from pathlib import Path

import coverage
import jax
import pytest

import splineax._devices as _devices_module
import splineax._solvers._auto as _auto_module

from ..fake_cudss import FakeCuDSS

NOTEBOOK = Path(__file__).parents[2] / "notebooks" / "colab_gpu_tests.ipynb"
SANITY_CHECK_FILE = "gpu_sanity_check.py"
REPORT_FILE = "gpu_coverage_report.py"


def _code_cells() -> list[str]:
    """Return the source of each code cell of the notebook."""
    cells = json.loads(NOTEBOOK.read_text())["cells"]
    return ["".join(cell["source"]) for cell in cells if cell["cell_type"] == "code"]


def _written_script(filename: str) -> str:
    """The body of the cell that starts with `%%writefile <filename>`."""
    magic = f"%%writefile {filename}\n"
    (script,) = [cell for cell in _code_cells() if cell.startswith(magic)]
    return script.removeprefix(magic)


@pytest.mark.parametrize("cell", _code_cells())
def test_notebook_cells_are_valid_python(cell: str) -> None:
    """Each notebook code cell is valid Python.

    A code cell parses with `ast.parse` after the lines that start with `%` are removed.
    These lines are the `%%writefile` magic and the other `%` magics.
    """
    lines = [line for line in cell.splitlines() if not line.startswith("%")]
    ast.parse("\n".join(lines))


def test_sanity_check_passes_on_a_fake_gpu(
    fake_cudss: FakeCuDSS,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The sanity check passes on a fake GPU.

    The sanity check cell selects `CuDSS` with `AutoSparseLinearSolver`. The script runs
    with a backend that reports `gpu` and with the fake cuDSS. It prints "iterative
    refinement around CuDSS" and "cuDSS is installed, selected, and solving on this
    GPU." The solve reaches the fake cuDSS, which records factorize and solve calls.
    """
    monkeypatch.setattr(jax, "default_backend", lambda: "gpu")
    monkeypatch.setattr(_auto_module, "is_cudss_available", lambda: True)
    monkeypatch.setattr(_devices_module, "is_cuda_backend_available", lambda: True)
    script = tmp_path / SANITY_CHECK_FILE
    script.write_text(_written_script(SANITY_CHECK_FILE))

    runpy.run_path(str(script), run_name="__main__")

    output = capsys.readouterr().out
    assert "iterative refinement around CuDSS" in output
    assert "cuDSS is installed, selected, and solving on this GPU." in output
    assert fake_cudss.factorize_calls, "the solve never reached the fake cuDSS"
    assert fake_cudss.solve_calls, "the solve never reached the fake cuDSS"


def test_sanity_check_fails_without_cudss(
    fake_cudss: FakeCuDSS, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The sanity check fails without cuDSS.

    The assert of the cell fails if `AutoSparseLinearSolver` selects another solver. The
    test makes `is_cudss_available` return false. The script then raises an
    `AssertionError` with the message "expected CuDSS".
    """
    del fake_cudss
    monkeypatch.setattr(_auto_module, "is_cudss_available", lambda: False)
    script = tmp_path / SANITY_CHECK_FILE
    script.write_text(_written_script(SANITY_CHECK_FILE))

    with pytest.raises(AssertionError, match="expected CuDSS"):
        runpy.run_path(str(script), run_name="__main__")


def test_coverage_report_lists_each_unexecuted_gpu_statement(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The report lists a statement with the pragma until the coverage data has it."""
    monkeypatch.chdir(tmp_path)
    script = tmp_path / REPORT_FILE
    script.write_text(_written_script(REPORT_FILE))
    report_module = runpy.run_path(str(script))
    source = tmp_path / "module.py"
    source.write_text(
        "def solve_on_cpu():\n"
        "    return 1\n"
        "\n"
        "\n"
        "def solve_on_gpu():  # pragma: gpu only\n"
        "    return 2\n"
    )
    (tmp_path / "project.toml").write_text(
        '[tool.coverage.run]\ndata_file = "data.coverage"\n'
        '[tool.coverage.report]\nexclude_also = ["# pragma: gpu only"]\n'
    )
    (tmp_path / "gpu.toml").write_text(
        '[tool.coverage.run]\ndata_file = "data.coverage"\n'
    )

    unexecuted_lines = []
    for executed_lines in ([1, 2, 5], [1, 2, 5, 6]):
        (tmp_path / "data.coverage").unlink(missing_ok=True)
        data = coverage.CoverageData(basename="data.coverage")
        data.add_lines({str(source): executed_lines})
        data.write()
        measured = coverage.Coverage(config_file="gpu.toml")
        measured.load()
        excluding = coverage.Coverage(config_file="project.toml")
        excluding.load()
        unexecuted_lines.append(
            report_module["find_unexecuted_gpu_lines"](measured, excluding, [source])
        )

    assert unexecuted_lines == [["module.py:6"], []]


@pytest.mark.parametrize(
    ("failed", "unexecuted", "status"),
    [(0, [], "PASS"), (1, [], "FAIL"), (0, ["module.py:6"], "FAIL")],
)
def test_coverage_report_status(
    tmp_path: Path, failed: int, unexecuted: list[str], status: str
) -> None:
    """The status is `PASS` only if no test failed and each GPU statement ran."""
    script = tmp_path / REPORT_FILE
    script.write_text(_written_script(REPORT_FILE))
    report_module = runpy.run_path(str(script))
    counts = {"passed": 3, "skipped": 1, "failed": failed, "errors": 0}

    report = report_module["format_report"](
        "src:a tests:b", "c0ffee", counts, unexecuted
    )

    lines = report.splitlines()
    assert lines[0] == "<!-- splineax-gpu-report -->"
    assert lines[-1] == "<!-- /splineax-gpu-report -->"
    assert f"Status: {status}" in lines
    assert "Fingerprint: src:a tests:b" in lines
