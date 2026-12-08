"""Unit tests for workflow YAML view, path inspection, and subpath compilation (14.4.0)."""
from __future__ import annotations

import json

import pytest

from power_loop.workflow import (
    WorkflowSpec,
    WorkflowToolPorts,
    inspect_workflow_yaml,
    resolve_workflow_path,
)
from power_loop.workflow.facade import prepare_workflow
from power_loop.workflow.yaml import WorkflowYamlError, compile_workflow_document

DIAMOND_YAML = """
name: Frontend Research With Ref
inputs:
  slug:
  requirement:
  deploy_env:
  ref_mode: "inspire"
jobs:
  ref_extractor:
    name: Reference Extractor
    prompt: "Extract ref DNA"
    output-file: outputs/fe-ref-dna.md
    with:
      slug: "${{ inputs.slug }}"
      ref_mode: "${{ inputs.ref_mode }}"
  corpus_scout:
    name: Corpus Scout
    needs: [ref_extractor]
    prompt: "Scout corpus"
    output-file: outputs/fe-corpus.md
    with:
      req: "${{ inputs.requirement }}"
      ref: "${{ needs.ref_extractor.output }}"
  token_lab:
    name: Token Lab
    needs: [ref_extractor]
    prompt: "Build tokens"
    output-file: outputs/fe-tokens.md
    with:
      req: "${{ inputs.requirement }}"
      ref: "${{ needs.ref_extractor.output }}"
  lib_scout:
    name: Lib Scout
    needs: [ref_extractor]
    prompt: "Scout libs"
    output-file: outputs/fe-libs.md
    with:
      deploy_env: "${{ inputs.deploy_env }}"
  brief_composer:
    name: Brief Composer
    needs: [ref_extractor, corpus_scout, token_lab, lib_scout]
    prompt: "Compose summary"
    output-file: outputs/fe-summary.md
    with:
      c: "${{ needs.corpus_scout.output }}"
      t: "${{ needs.token_lab.output }}"
      l: "${{ needs.lib_scout.output }}"
"""

LOOP_YAML = """
name: Loop Workflow
inputs:
  topic:
jobs:
  plan:
    prompt: "Plan"
    with:
      topic: "${{ inputs.topic }}"
  dev:
    needs: [plan]
    prompt: "Dev"
  review:
    needs: [dev]
    prompt: "Review"
    outputs:
      pass: boolean
  ship:
    needs: [fix_loop]
    prompt: "Ship"
loops:
  fix_loop:
    jobs: [dev, review]
    until: "${{ needs.review.outputs.pass }}"
    max-iterations: 3
"""


def _no_skill(_skill: str, _path: str) -> str | None:
    return None


def test_inspect_workflow_yaml_diamond():
    view = inspect_workflow_yaml(DIAMOND_YAML, where="research-with-ref.yaml")
    assert view["name"] == "Frontend Research With Ref"
    assert view["node_count"] == 5
    assert view["roots"] == ["ref_extractor"]
    assert view["sinks"] == ["brief_composer"]
    assert view["layers"] == [
        ["ref_extractor"],
        ["corpus_scout", "lib_scout", "token_lab"],
        ["brief_composer"],
    ]
    assert "ref_extractor -> token_lab" in view["edges"]
    assert set(view["inputs"]["required"]) == {"slug", "requirement", "deploy_env"}
    assert view["inputs"]["optional"] == {"ref_mode": "inspire"}
    assert ["ref_extractor", "token_lab"] in view["executable_paths"]
    assert ["ref_extractor", "corpus_scout", "lib_scout", "token_lab", "brief_composer"] in view["executable_paths"]
    # Every path advertised by view MUST be directly executable (dependency-closed)
    for ep in view["executable_paths"]:
        assert resolve_workflow_path(DIAMOND_YAML, path=ep)["valid"] is True


def test_inspect_workflow_yaml_bounds_large_graph():
    # 19 nodes (> max_enum_nodes=12) -> executable_paths omitted cleanly
    jobs = ["  n0:\n    prompt: root"]
    prev = "n0"
    for i in range(6):
        a, b, m = f"a{i}", f"b{i}", f"m{i}"
        jobs.append(f"  {a}:\n    needs: [{prev}]\n    prompt: a")
        jobs.append(f"  {b}:\n    needs: [{prev}]\n    prompt: b")
        jobs.append(f"  {m}:\n    needs: [{a}, {b}]\n    prompt: m")
        prev = m
    big_yaml = "name: Big\njobs:\n" + "\n".join(jobs)
    view = inspect_workflow_yaml(big_yaml, where="big.yaml")
    assert view["node_count"] == 19
    assert "executable_paths" not in view
    assert "executable_paths_omitted" in view


def test_resolve_workflow_path_queries_and_validation():
    # to_node auto-computes minimal ancestor closure
    r1 = resolve_workflow_path(DIAMOND_YAML, to_node="token_lab", where="d.yaml")
    assert r1["valid"] is True
    assert r1["path"] == ["ref_extractor", "token_lab"]
    assert r1["edges"] == ["ref_extractor -> token_lab"]
    assert r1["outputs"] == ["outputs/fe-ref-dna.md", "outputs/fe-tokens.md"]
    # deploy_env is only used by lib_scout (not in path) -> excluded from required_inputs!
    assert r1["required_inputs"] == ["slug", "requirement"]

    # explicit invalid path (missing upstream ref_extractor) returns suggested_path
    r2 = resolve_workflow_path(DIAMOND_YAML, path=["token_lab"], where="d.yaml")
    assert r2["valid"] is False
    assert r2["suggested_path"] == ["ref_extractor", "token_lab"]

    # multi-branch valid prefix subgraph is allowed
    r3 = resolve_workflow_path(
        DIAMOND_YAML, path=["ref_extractor", "corpus_scout", "token_lab"], where="d.yaml"
    )
    assert r3["valid"] is True
    assert r3["layers"] == [["ref_extractor"], ["corpus_scout", "token_lab"]]

    # unreachable from_node -> to_node rejected
    r4 = resolve_workflow_path(DIAMOND_YAML, from_node="corpus_scout", to_node="token_lab")
    assert r4["valid"] is False


def test_compile_workflow_document_with_path_prunes_and_relaxes_unused_inputs():
    # deploy_env is required on full graph, but ONLY used by lib_scout; subpath omits it cleanly
    spec = compile_workflow_document(
        DIAMOND_YAML,
        {"slug": "demo", "requirement": "warm paper"},
        load_file=_no_skill,
        where="research-with-ref.yaml",
        path=["ref_extractor", "token_lab"],
    )
    assert spec.metadata.get("workflow_path") == ["ref_extractor", "token_lab"]
    data = spec.to_dict()
    assert data["root"]["type"] == "sequence"
    ids = [step["id"] for step in data["root"]["steps"]]
    assert ids == ["ref_extractor", "token_lab"]

    # Missing upstream dependency raises WorkflowYamlError with suggested_path
    with pytest.raises(WorkflowYamlError) as ei:
        compile_workflow_document(
            DIAMOND_YAML,
            {"slug": "demo", "requirement": "warm paper"},
            load_file=_no_skill,
            path=["token_lab"],
        )
    msg = "\n".join(ei.value.problems)
    assert "ref_extractor" in msg
    assert "suggested" in msg.lower() or "建议" in msg


def test_loop_integrity_in_path_validation():
    # Slicing a loop in half must fail
    bad = resolve_workflow_path(LOOP_YAML, path=["plan", "dev"])
    assert bad["valid"] is False
    assert any("fix_loop" in p for p in bad["problems"])

    # Selecting full loop body works and compiles cleanly
    spec = WorkflowSpec.from_yaml(
        LOOP_YAML,
        args={"topic": "t"},
        path=["plan", "dev", "review"],
    )
    assert spec.metadata.get("workflow_path") == ["plan", "dev", "review"]


@pytest.mark.asyncio
async def test_prepare_workflow_passes_path_and_sets_metadata():
    def load_spec(ref, args, *, path=None):
        return compile_workflow_document(
            DIAMOND_YAML, args, load_file=_no_skill, where=ref, path=path
        )

    ports = WorkflowToolPorts(load_spec=load_spec, allow_inline_spec=False, inherit_parent_tools=False)
    prepared = await prepare_workflow(
        {
            "file": "skill:fe/research.yaml",
            "path": ["ref_extractor", "token_lab"],
            "args": {"slug": "s1", "requirement": "r1"},
            "note": "only tokens with ref",
        },
        ports,
        enforce_note=True,
    )
    assert prepared.spec.metadata.get("workflow_path") == ["ref_extractor", "token_lab"]
    assert prepared.note == "only tokens with ref"
    assert json.dumps(prepared.spec.to_dict())
