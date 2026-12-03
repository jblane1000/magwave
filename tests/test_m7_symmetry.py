"""Tests for optional frame.symmetry schema declaration and Fem2dEngine refusal."""

from __future__ import annotations

import copy
import json
from typing import Any

import pytest

from magwave.benchmarks import load_corpus
from magwave.cases import SCHEMA, Case, CaseError, FrameSpec
from magwave.fem2d.engine import E_NOT_AXISYMMETRIC, Fem2dEngine
from magwave.validate import validate_case_data


def _base_case_doc() -> dict[str, Any]:
    return {
        "schema": SCHEMA,
        "name": "symmetry_test_case",
        "description": "Minimal case for frame.symmetry validation",
        "sources": ["unit test"],
        "tolerance": 1e-3,
        "units": {"length": "m", "field": "T", "current": "A", "force": "N"},
        "frame": {"axis": "z"},
        "components": [
            {
                "type": "uniform_field",
                "name": "bg",
                "h0": 10000.0,
            }
        ],
        "probes": [{"point": [0.0, 0.0, 0.0], "quantity": "B", "component": "z"}],
        "expected": [
            {
                "check": "uniform_Bz",
                "quantity": "Bz",
                "value": 0.012566370614359173,
                "unit": "T",
                "tolerance": 1e-3,
                "source": "unit test",
            }
        ],
    }


def test_frame_spec_default_symmetry_is_axisymmetric() -> None:
    frame = FrameSpec()
    assert frame.symmetry == "axisymmetric"
    assert frame.to_dict() == {"axis": "z"}
    assert "symmetry" not in frame.to_dict()


def test_case_without_symmetry_roundtrips_byte_identically() -> None:
    doc = _base_case_doc()
    raw_text = json.dumps(doc, indent=2, sort_keys=True) + "\n"
    case = Case.from_json(raw_text)
    assert case.frame.symmetry == "axisymmetric"
    out_dict = case.to_dict()
    assert "symmetry" not in out_dict["frame"]
    assert out_dict == doc
    assert case.to_json() == raw_text


def test_frame_symmetry_none_roundtrips_and_fem2d_refuses() -> None:
    doc = _base_case_doc()
    doc["frame"]["symmetry"] = "none"
    report = validate_case_data(doc)
    assert report.valid, report.errors

    case = Case.from_dict(doc)
    assert case.frame.symmetry == "none"
    assert case.to_dict() == doc

    problems = Fem2dEngine().validate(case)
    assert len(problems) == 1
    problem = problems[0]
    assert problem.is_error
    assert problem.code == E_NOT_AXISYMMETRIC
    assert "none" in problem.message
    assert "--engine elmer" in problem.message


@pytest.mark.parametrize("bad_sym", ["planar", "3d", "", 123, None])
def test_unknown_symmetry_is_refused(bad_sym: Any) -> None:
    doc = copy.deepcopy(_base_case_doc())
    doc["frame"]["symmetry"] = bad_sym
    with pytest.raises(CaseError, match=r"case\.frame\.symmetry"):
        Case.from_dict(doc)

    report = validate_case_data(doc)
    assert not report.valid
    assert any(err.path == "case.frame.symmetry" for err in report.errors)


def test_all_27_benchmark_cases_have_axisymmetric_symmetry() -> None:
    cases = load_corpus()
    assert len(cases) == 27
    for case in cases:
        assert case.frame.symmetry == "axisymmetric"
