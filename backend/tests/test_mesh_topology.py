import hashlib
import os
from pathlib import Path

import numpy as np
import pytest
import trimesh

from src.assets import export_presets
from src.assets.glb_validator import build_quality_audit, validate_glb_file
from src.assets.mesh_metrics import compute_mesh_quality_metrics, topology_regression
from src.assets.meshopt_simplifier import (
    _pack_glb,
    _parse_glb,
    _read_indices_uint32,
    _remove_collapsed_face_pairs,
    simplify_glb_with_meshoptimizer,
)


def write_mesh(path: Path, mesh: trimesh.Trimesh) -> Path:
    path.write_bytes(trimesh.exchange.gltf.export_glb(mesh))
    return path


def test_topology_ignores_attribute_seams_and_counts_collapsed_triangles(tmp_path):
    box = trimesh.creation.box()
    vertices = box.vertices[box.faces].reshape(-1, 3)
    faces = np.arange(len(vertices)).reshape(-1, 3)
    faces = np.vstack([faces, [0, 0, 1]])
    split = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    topology = compute_mesh_quality_metrics(write_mesh(tmp_path / "split.glb", split))
    assert topology["watertight"]
    assert topology["connected_components"] == 1
    assert topology["degenerate_faces"] == 1
    assert topology["winding_consistent"]

    box.faces[0] = box.faces[0, ::-1]
    flipped = compute_mesh_quality_metrics(write_mesh(tmp_path / "flipped.glb", box))
    assert flipped["watertight"]
    assert flipped["inconsistent_winding_edges"] == 3
    assert topology_regression(topology, flipped) == "introduced inconsistent face winding"


def test_topology_guard_preserves_closed_source_with_existing_nonmanifold_edges():
    before = {"boundary_edges": 0, "connected_components": 1, "watertight": False, "non_manifold_edges": 1}
    after = {**before, "non_manifold_edges": 99}
    assert topology_regression(before, after) == "substantially increased non-manifold edges"


def test_perforations_warn_and_export_keeps_solid_source(tmp_path, monkeypatch):
    solid = trimesh.creation.icosphere(subdivisions=2)
    # Remove separated faces around the shell, leaving one edge-connected surface.
    removed = set()
    neighbors = {i: set() for i in range(len(solid.faces))}
    for a, b in solid.face_adjacency:
        neighbors[a].add(b)
        neighbors[b].add(a)
    for face in range(0, len(solid.faces), 10):
        if not (neighbors[face] & removed):
            removed.add(face)
    damaged = solid.copy()
    damaged.update_faces([i for i in range(len(solid.faces)) if i not in removed])
    source = write_mesh(tmp_path / "master.glb", solid)
    candidate = write_mesh(tmp_path / "candidate.glb", damaged)
    topology = compute_mesh_quality_metrics(candidate)
    assert topology["connected_components"] == 1
    assert topology["boundary_components"] >= 8
    assert topology["severely_perforated"]
    report = build_quality_audit(
        requested_params={"texture_size": 0}, worker_telemetry={},
        glb_report=validate_glb_file(candidate, require_textures=False), mesh_metrics=topology,
    )
    assert any("widespread openings" in warning for warning in report["quality_warnings"])
    master_hash = hashlib.sha256(source.read_bytes()).digest()
    monkeypatch.setattr(export_presets, "simplify_glb_with_meshoptimizer", lambda *_: (candidate.read_bytes(), {}))
    output = tmp_path / "export.glb"
    result = export_presets.generate_export_preset(source, output, "web_50k_1k")
    assert "opened a mesh" in result["decimation_limitation"]
    assert result["simplification_status"] == "fallback"
    assert result["reason_code"] == "boundary_guard_triggered"
    assert result["applied_backend"] is None
    assert result["topology"]["simplified_candidate"]["severely_perforated"]
    assert compute_mesh_quality_metrics(output)["watertight"]
    assert hashlib.sha256(source.read_bytes()).digest() == master_hash


@pytest.mark.parametrize(
    ("mode", "existing_opening"),
    [("adaptive", False), ("adaptive", True), ("unlocked", False), ("locked", False)],
)
def test_export_boundary_mode_allows_a_small_opening_only_when_configured(
    tmp_path, monkeypatch, mode, existing_opening,
):
    def sphere_with_opening(subdivisions, opening_scale):
        mesh = trimesh.creation.icosphere(subdivisions=subdivisions)
        corner_ids = mesh.faces[0]
        corners = mesh.vertices[corner_ids]
        center = corners.mean(axis=0)
        mesh.vertices[corner_ids] = center + (corners - center) * opening_scale
        mesh.update_faces(np.arange(1, len(mesh.faces)))
        return mesh

    source_mesh = sphere_with_opening(6, 0.1) if existing_opening else trimesh.creation.icosphere(subdivisions=6)
    source = write_mesh(tmp_path / "master.glb", source_mesh)
    original = source.read_bytes()
    small_opening = sphere_with_opening(5, 0.1)
    candidate = write_mesh(tmp_path / "candidate.glb", small_opening)
    larger_opening = write_mesh(tmp_path / "larger.glb", sphere_with_opening(5, 1))
    budgets = []

    def simplify(_, budget, options):
        budgets.append((budget, options.lock_border))
        assert options.target_error == 0.02
        selected = larger_opening if existing_opening and options.lock_border else candidate
        return selected.read_bytes(), {"result_error": 0.007}

    monkeypatch.setattr(export_presets, "simplify_glb_with_meshoptimizer", simplify)
    result = export_presets.generate_export_preset(
        source, tmp_path / "export.glb", "web_50k_1k", boundary_mode=mode, target_error=0.02,
    )
    assert source.read_bytes() == original
    if mode == "locked":
        assert result["reason_code"] == "boundary_guard_triggered"
        assert result["applied_target_error"] is None
        assert budgets == [(50_000, True), (62_500, True), (75_000, True)]
    else:
        assert result["applied_backend"] == "meshoptimizer"
        assert result["applied_target_error"] == 0.02
        assert result["face_count"] == len(small_opening.faces)
        if existing_opening:
            assert result["reason_code"] == "boundary_lock_relaxed"
            assert result["applied_lock_border"] is False
            assert budgets == [(50_000, True), (50_000, False)]
        else:
            assert budgets == [(50_000, mode == "adaptive")]


@pytest.mark.parametrize(
    ("fragment_size", "expected_status", "expected_faces"),
    [(.005, "simplified", 320), (.3, "fallback", 1292)],
)
def test_export_ignores_only_micro_islands(tmp_path, monkeypatch, fragment_size, expected_status, expected_faces):
    main = trimesh.creation.icosphere(subdivisions=3)
    fragment = trimesh.creation.box(extents=[fragment_size] * 3)
    fragment.apply_translation([1.2, 0, 0])
    source = write_mesh(tmp_path / "master.glb", trimesh.util.concatenate([main, fragment]))
    original = source.read_bytes()
    candidate = write_mesh(tmp_path / "candidate.glb", trimesh.creation.icosphere(subdivisions=2))
    monkeypatch.setattr(export_presets, "simplify_glb_with_meshoptimizer", lambda *_: (candidate.read_bytes(), {}))

    output = tmp_path / "export.glb"
    result = export_presets.generate_export_preset(source, output, "web_50k_1k")

    assert result["simplification_status"] == expected_status
    assert result["face_count"] == validate_glb_file(output, require_textures=False).face_count == expected_faces
    assert source.read_bytes() == original


def test_saved_locomotive_and_comparison_assets():
    asset_dir = os.getenv("OPENMESH_TEST_ASSET_DIR")
    if not asset_dir:
        pytest.skip("Set OPENMESH_TEST_ASSET_DIR to the local Studio assets directory.")
    root = Path(asset_dir)
    locomotive = compute_mesh_quality_metrics(root / "1c61f6b6fb06" / "master.glb", include_uv=False)
    material = compute_mesh_quality_metrics(root / "1c61f6b6fb06" / "refined_materials.glb", include_uv=False)
    assert locomotive["severely_perforated"]
    assert locomotive["boundary_edges"] > 400_000
    assert locomotive == material
    car = compute_mesh_quality_metrics(root / "cd44c35382e2" / "master.glb", include_uv=False)
    water_works = compute_mesh_quality_metrics(root / "3841392fc5a3" / "master.glb", include_uv=False)
    old_export = compute_mesh_quality_metrics(root / "3841392fc5a3" / "web_50k_1k.glb", include_uv=False)
    for topology in (car, water_works, old_export):
        assert topology["boundary_edges"] == 0
        assert not topology["severely_perforated"]
    assert topology_regression(water_works, old_export) == "removed or merged separate mesh components"


def test_collapsed_face_cleanup_preserves_existing_coincident_faces():
    positions = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 0]], dtype=np.float32)
    source = np.array([0, 1, 3, 0, 2, 3, 3, 2, 4], dtype=np.uint32)
    # The extra pair only coincides after accounting for split vertex 4.
    candidate = np.concatenate([source, np.array([0, 1, 2, 2, 1, 4], dtype=np.uint32)])
    np.testing.assert_array_equal(_remove_collapsed_face_pairs(positions, source, candidate), source)


def test_simplification_preserves_shared_material_accessors(tmp_path):
    sphere = trimesh.creation.icosphere(subdivisions=3)
    source = write_mesh(tmp_path / "split.glb", sphere)
    gltf, binary = _parse_glb(source.read_bytes())
    primitives = gltf["meshes"][0]["primitives"]
    first = primitives[0]
    second = {**first, "attributes": dict(first["attributes"])}
    primitives.append(second)
    views, accessors = gltf["bufferViews"], gltf["accessors"]
    binary = bytearray(binary)

    # Reproduce the opaque and glass layout where both primitives share all vertex attributes.
    mask = sphere.triangles_center[:, 0] < -0.92
    for primitive, faces in [(first, sphere.faces[~mask]), (second, sphere.faces[mask])]:
        data = faces.astype("<u4").tobytes()
        views.append({"buffer": 0, "byteOffset": len(binary), "byteLength": len(data)})
        binary.extend(data)
        primitive["indices"] = len(accessors)
        accessors.append({
            "bufferView": len(views) - 1, "componentType": 5125, "count": faces.size, "type": "SCALAR",
        })
    source.write_bytes(_pack_glb(gltf, bytes(binary)))
    simplified, _ = simplify_glb_with_meshoptimizer(source, target_faces=250)
    gltf, binary = _parse_glb(simplified)
    first, second = gltf["meshes"][0]["primitives"]
    counts = [gltf["accessors"][p["attributes"]["POSITION"]]["count"] for p in (first, second)]
    assert first["attributes"]["POSITION"] != second["attributes"]["POSITION"]
    for primitive, count in zip((first, second), counts, strict=True):
        indices = _read_indices_uint32(primitive, gltf["accessors"], gltf["bufferViews"], binary, count)
        assert indices.max() < count
