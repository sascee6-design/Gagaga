#!/usr/bin/env python3
"""
add_chest_size_presets.py
=========================
Final studio-master figurine polish & strictly ordered, mirror-exact
Size_0 (Flat) .. Size_8 Shape Key generator for Blender 4.2 - 5.3+:
  - Full-body UV-safe bilateral L/R symmetrization (native mathutils.kdtree.KDTree)
    with before/after symmetry verification.
  - 9 strictly ordered Shape Keys (Basis, Size_0..Size_8) + custom metadata properties:
      Size_0: Completely flat stylized upper torso (smooth ribcage-plane projection)
      Size_1: -0.34
      Size_2: -0.22
      Size_3: -0.11
      Size_4:  0.00 (Original symmetric Basis)
      Size_5: +0.10
      Size_6: +0.20
      Size_7: +0.30
      Size_8: +0.40
  - Every preset is mirror-locked (mirror_max_diff == 0.0 on exact mirror pairs).
  - Clean packed .blend (zstd) + .glb with ordered Morph Targets + .morphs.json.
  - High-quality Cycles renders (128 spp @ 1024px), 3x3 landscape & portrait sheets
    (Size_0_to_8_sheet.png, Size_0_to_8_portrait_sheet.png), and 4-angle turnaround.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import bpy
import numpy as np
from mathutils import Vector
from mathutils.kdtree import KDTree

PRESET_DEFS: List[Tuple[str, str, float]] = [
    ("Size_0", "Flat", -1.00),
    ("Size_1", "-0.34", -0.34),
    ("Size_2", "-0.22", -0.22),
    ("Size_3", "-0.11", -0.11),
    ("Size_4", "0.00 Basis", 0.00),
    ("Size_5", "+0.10", 0.10),
    ("Size_6", "+0.20", 0.20),
    ("Size_7", "+0.30", 0.30),
    ("Size_8", "+0.40", 0.40),
]


def smoothstep01(t: np.ndarray) -> np.ndarray:
    t = np.clip(t, 0.0, 1.0)
    return (t * t * (3.0 - 2.0 * t)).astype(np.float32)


def parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    p = argparse.ArgumentParser(description="Final mirror-exact Size_0 (Flat)..Size_8 Shape Keys")
    p.add_argument("--input", default="", help="Optional .glb/.gltf input (omit if opening .blend directly)")
    p.add_argument("--out", default="model_size_presets.blend", help="Output .blend path")
    p.add_argument("--out-glb", default="model_size_presets.glb", help="Output .glb path with morph targets")
    p.add_argument("--mesh-name", default="", help="Optional target mesh object name")
    p.add_argument("--anchor-x", type=float, default=0.0, help="Override L/R X offset from midline (0 = auto)")
    p.add_argument("--anchor-y", type=float, default=0.0, help="Override front anchor Y (0 = auto)")
    p.add_argument("--anchor-z", type=float, default=0.0, help="Override anchor Z (0 = auto)")
    p.add_argument("--radius", type=float, default=0.0, help="Override Gaussian influence radius (0 = auto from height)")
    p.add_argument("--no-symmetrize", action="store_true", help="Skip full-body L/R symmetrization pass")
    p.add_argument("--preview-dir", default="", help="Optional directory to render preview PNGs and sheets")
    p.add_argument("--samples", type=int, default=128, help="Cycles samples for final preview renders")
    p.add_argument("--render-res", type=int, default=1024, help="Square resolution for final preview renders")
    return p.parse_args(argv)


def pick_body_mesh(mesh_name: str) -> bpy.types.Object:
    if mesh_name and mesh_name in bpy.data.objects:
        return bpy.data.objects[mesh_name]
    meshes = [o for o in bpy.data.objects if o.type == "MESH" and len(o.data.vertices) > 0]
    if not meshes:
        raise RuntimeError("No non-empty mesh object found.")
    return sorted(meshes, key=lambda o: len(o.data.vertices), reverse=True)[0]


def symmetrize_mesh_kdtree(obj: bpy.types.Object) -> Tuple[dict, np.ndarray]:
    mesh = obj.data
    nv = len(mesh.vertices)
    co = np.empty(nv * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", co)
    co = co.reshape((nv, 3))

    z_min, z_max = float(co[:, 2].min()), float(co[:, 2].max())
    height = max(z_max - z_min, 1e-6)
    tol = 0.012 * height
    mid_eps = 0.0004 * height

    kd = KDTree(nv)
    for i in range(nv):
        kd.insert((float(co[i, 0]), float(co[i, 1]), float(co[i, 2])), i)
    kd.balance()

    mirror_idx = np.full(nv, -1, dtype=np.int32)
    new_co = co.copy()
    err_before: List[float] = []
    matched = 0

    for i in range(nv):
        x, y, z = float(co[i, 0]), float(co[i, 1]), float(co[i, 2])
        if abs(x) < mid_eps:
            new_co[i, 0] = 0.0
            mirror_idx[i] = i
            matched += 1
            continue
        loc, idx, dist = kd.find((-x, y, z))
        if dist <= tol:
            mirror_idx[i] = idx
            matched += 1
            err_before.append(dist)
            mx = 0.5 * (abs(x) + abs(loc[0]))
            my = 0.5 * (y + loc[1])
            mz = 0.5 * (z + loc[2])
            new_co[i, 0] = mx if x > 0.0 else -mx
            new_co[i, 1] = my
            new_co[i, 2] = mz

    exact_pairs = 0
    for i in range(nv):
        j = int(mirror_idx[i])
        if j > i and mirror_idx[j] == i:
            mx = 0.5 * (abs(new_co[i, 0]) + abs(new_co[j, 0]))
            my = 0.5 * (new_co[i, 1] + new_co[j, 1])
            mz = 0.5 * (new_co[i, 2] + new_co[j, 2])
            sx = 1.0 if co[i, 0] >= 0.0 else -1.0
            new_co[i] = (sx * mx, my, mz)
            new_co[j] = (-sx * mx, my, mz)
            exact_pairs += 1

    kd2 = KDTree(nv)
    for i in range(nv):
        kd2.insert((float(new_co[i, 0]), float(new_co[i, 1]), float(new_co[i, 2])), i)
    kd2.balance()
    err_after: List[float] = []
    sample_step = max(1, nv // 20000)
    for i in range(0, nv, sample_step):
        x, y, z = float(new_co[i, 0]), float(new_co[i, 1]), float(new_co[i, 2])
        _, _, d = kd2.find((-x, y, z))
        err_after.append(d)

    mesh.vertices.foreach_set("co", new_co.ravel())
    if hasattr(mesh, "polygons") and len(mesh.polygons) > 0:
        mesh.polygons.foreach_set("use_smooth", np.ones(len(mesh.polygons), dtype=bool))
    mesh.update()

    mean_before = float(np.mean(err_before)) if err_before else 0.0
    mean_after = float(np.mean(err_after)) if err_after else 0.0
    max_after = float(np.max(err_after)) if err_after else 0.0
    print(
        f"[SYMMETRY] matched={matched}/{nv} ({exact_pairs} exact pairs) | "
        f"mean_before={mean_before:.6f} -> mean_after={mean_after:.6f}, max_after={max_after:.6f}"
    )
    return {
        "matched_vertices": matched,
        "total_vertices": nv,
        "exact_mirror_pairs": exact_pairs,
        "mean_asymmetry_before_units": round(mean_before, 6),
        "mean_asymmetry_after_units": round(mean_after, 6),
        "max_asymmetry_after_units": round(max_after, 6),
    }, mirror_idx


def polish_materials(obj: bpy.types.Object) -> int:
    touched = 0
    for mat in obj.data.materials:
        if mat is None or not mat.use_nodes:
            continue
        nt = mat.node_tree
        bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf is None:
            continue

        for n in nt.nodes:
            if n.type == "TEX_IMAGE" and n.image is not None:
                is_color_tex = False
                for lk in n.outputs.get("Color", []).links if "Color" in n.outputs else []:
                    if lk.to_socket.name == "Base Color":
                        is_color_tex = True
                try:
                    n.image.colorspace_settings.name = "sRGB" if is_color_tex else "Non-Color"
                except Exception:
                    pass
            elif n.type == "NORMAL_MAP" and "Strength" in n.inputs:
                n.inputs["Strength"].default_value = min(float(n.inputs["Strength"].default_value), 0.72)

        base_in = bsdf.inputs.get("Base Color")
        if base_in is not None and base_in.is_linked:
            src_sock = base_in.links[0].from_socket
            if src_sock.node.name != "StudioGrade_BC":
                hsv = nt.nodes.new("ShaderNodeHueSaturation")
                hsv.name = "StudioGrade_HSV"
                hsv.inputs["Hue"].default_value = 0.5
                hsv.inputs["Saturation"].default_value = 1.24
                hsv.inputs["Value"].default_value = 0.86

                bc = nt.nodes.new("ShaderNodeBrightContrast")
                bc.name = "StudioGrade_BC"
                bc.inputs["Bright"].default_value = -0.02
                bc.inputs["Contrast"].default_value = 0.10

                nt.links.new(src_sock, hsv.inputs["Color"])
                nt.links.new(hsv.outputs["Color"], bc.inputs["Color"])
                nt.links.new(bc.outputs["Color"], base_in)

        for sock_name, val in [
            ("Subsurface Weight", 0.18),
            ("Subsurface Scale", 0.014),
            ("Specular IOR Level", 0.46),
            ("Coat Weight", 0.14),
            ("Coat Roughness", 0.26),
        ]:
            if sock_name in bsdf.inputs and not bsdf.inputs[sock_name].is_linked:
                try:
                    bsdf.inputs[sock_name].default_value = val
                except Exception:
                    pass

        if "Subsurface Radius" in bsdf.inputs and not bsdf.inputs["Subsurface Radius"].is_linked:
            try:
                bsdf.inputs["Subsurface Radius"].default_value = (1.0, 0.46, 0.32)
            except Exception:
                pass

        rough_in = bsdf.inputs.get("Roughness")
        if rough_in is not None and not rough_in.is_linked:
            rough_in.default_value = 0.38

        touched += 1
    print(f"[SHADING] Polished {touched} Principled BSDF material(s).")
    return touched


def detect_anchors(co: np.ndarray, args: argparse.Namespace) -> Tuple[np.ndarray, np.ndarray, float, float]:
    z_min, z_max = float(co[:, 2].min()), float(co[:, 2].max())
    height = max(z_max - z_min, 1e-6)
    z_norm = (co[:, 2] - z_min) / height

    band = (
        (z_norm > 0.56)
        & (z_norm < 0.77)
        & (co[:, 1] < 0.0)
        & (np.abs(co[:, 0]) > 0.008 * height)
        & (np.abs(co[:, 0]) < 0.15 * height)
    )
    pts = co[band]
    if pts.shape[0] < 50:
        cx = args.anchor_x if args.anchor_x > 0 else 0.052 * height
        cy = args.anchor_y if args.anchor_y != 0 else -0.058 * height
        cz = args.anchor_z if args.anchor_z > 0 else z_min + 0.665 * height
    else:
        left_pts = pts[pts[:, 0] > 0.0]
        y_thr = float(np.percentile(left_pts[:, 1], 3.0))
        apex = left_pts[left_pts[:, 1] <= y_thr]
        cx = args.anchor_x if args.anchor_x > 0 else float(apex[:, 0].mean())
        cy = args.anchor_y if args.anchor_y != 0 else float(apex[:, 1].mean()) + 0.032 * height
        cz = args.anchor_z if args.anchor_z > 0 else float(apex[:, 2].mean())

    radius = args.radius if args.radius > 0 else 0.088 * height
    left_anchor = np.array([cx, cy, cz], dtype=np.float32)
    right_anchor = np.array([-cx, cy, cz], dtype=np.float32)
    return left_anchor, right_anchor, radius, height


def laplacian_smooth_masked(mesh: bpy.types.Mesh, co: np.ndarray, mask: np.ndarray, iterations: int = 36, lam: float = 0.55) -> np.ndarray:
    """Fast pure-NumPy masked Laplacian smoothing on mesh edge adjacency (zero topology/UV change)."""
    nv = len(co)
    ne = len(mesh.edges)
    if ne == 0 or iterations <= 0:
        return co
    edge_verts = np.empty(ne * 2, dtype=np.int32)
    mesh.edges.foreach_get("vertices", edge_verts)
    edge_verts = edge_verts.reshape((ne, 2))
    u = edge_verts[:, 0]
    v = edge_verts[:, 1]

    deg = np.zeros(nv, dtype=np.float32)
    np.add.at(deg, u, 1.0)
    np.add.at(deg, v, 1.0)
    deg = np.maximum(deg, 1.0)[:, None]

    w = np.clip(mask, 0.0, 1.0)[:, None].astype(np.float32)
    out = co.astype(np.float32).copy()
    active = mask > 1e-4
    if not np.any(active):
        return out

    for _ in range(iterations):
        acc = np.zeros_like(out)
        np.add.at(acc, u, out[v])
        np.add.at(acc, v, out[u])
        avg = acc / deg
        out = out + (lam * w) * (avg - out)
    return out


def compute_flat_ribcage_disp(
    mesh: bpy.types.Mesh,
    basis_co: np.ndarray,
    left_a: np.ndarray,
    right_a: np.ndarray,
    radius: float,
    height: float,
) -> np.ndarray:
    """Builds a completely flat, smooth male/androgynous mannequin torso with zero overhang lip."""
    mid_x = np.abs(basis_co[:, 0]) < 0.045 * height
    front_side = basis_co[:, 1] < 0.0
    upper_ref = mid_x & front_side & (basis_co[:, 2] > left_a[2] + 0.068 * height) & (basis_co[:, 2] < left_a[2] + 0.110 * height)
    lower_ref = mid_x & front_side & (basis_co[:, 2] > left_a[2] - 0.130 * height) & (basis_co[:, 2] < left_a[2] - 0.078 * height)

    if np.count_nonzero(upper_ref) >= 10 and np.count_nonzero(lower_ref) >= 10:
        z_hi = float(np.median(basis_co[upper_ref, 2]))
        y_hi = float(np.median(basis_co[upper_ref, 1]))
        z_lo = float(np.median(basis_co[lower_ref, 2]))
        y_lo = float(np.median(basis_co[lower_ref, 1]))
        slope = (y_hi - y_lo) / max(z_hi - z_lo, 1e-6)
        intercept = y_lo - slope * z_lo
    else:
        slope = 0.0
        intercept = float(left_a[1] + 0.055 * height)

    k_curve = 0.012 / max(height, 1e-4)
    y_target = slope * basis_co[:, 2] + intercept + k_curve * (basis_co[:, 0] ** 2)

    front_mask = smoothstep01((-basis_co[:, 1] - (left_a[1] + 0.088 * height)) / (0.042 * height))
    z_low = smoothstep01((basis_co[:, 2] - (left_a[2] - 0.105 * height)) / (0.042 * height))
    z_high = smoothstep01(((left_a[2] + 0.105 * height) - basis_co[:, 2]) / (0.044 * height))
    arm_cut = smoothstep01((0.150 * height - np.abs(basis_co[:, 0])) / (0.038 * height))
    region = (front_mask * z_low * z_high * arm_cut).astype(np.float32)

    co_flat = basis_co.copy()
    dy = np.maximum(0.0, y_target - basis_co[:, 1]) * region
    co_flat[:, 1] += dy

    fold_band = smoothstep01((left_a[2] - basis_co[:, 2]) / (0.035 * height)) * region
    pull_ratio = np.clip(dy / (0.08 * height), 0.0, 1.0)
    co_flat[:, 2] += (0.030 * height) * fold_band * pull_ratio

    smooth_mask = np.clip(region * 1.15, 0.0, 1.0)
    co_flat = laplacian_smooth_masked(mesh, co_flat, smooth_mask, iterations=40, lam=0.60)

    dy2 = np.maximum(0.0, y_target - co_flat[:, 1]) * (region * 0.65)
    co_flat[:, 1] += dy2
    co_flat = laplacian_smooth_masked(mesh, co_flat, smooth_mask, iterations=18, lam=0.50)

    return (co_flat - basis_co).astype(np.float32)


def add_ordered_mirror_shape_keys(obj: bpy.types.Object, args: argparse.Namespace, mirror_idx: np.ndarray | None) -> dict:
    mesh = obj.data
    nv = len(mesh.vertices)
    basis_co = np.empty(nv * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", basis_co)
    basis_co = basis_co.reshape((nv, 3))

    left_a, right_a, radius, height = detect_anchors(basis_co, args)
    print(f"[PRESETS] height={height:.4f} | L={left_a.tolist()} | R={right_a.tolist()} | radius={radius:.4f}")

    sx = 0.88 * radius
    sy = 1.00 * radius
    sz = 1.02 * radius
    dl2 = ((basis_co[:, 0] - left_a[0]) / sx) ** 2 + ((basis_co[:, 1] - left_a[1]) / sy) ** 2 + ((basis_co[:, 2] - left_a[2]) / sz) ** 2
    dr2 = ((basis_co[:, 0] - right_a[0]) / sx) ** 2 + ((basis_co[:, 1] - right_a[1]) / sy) ** 2 + ((basis_co[:, 2] - right_a[2]) / sz) ** 2
    wl = np.exp(-0.5 * dl2).astype(np.float32)
    wr = np.exp(-0.5 * dr2).astype(np.float32)

    front_mask = smoothstep01((-basis_co[:, 1] - (left_a[1] + 0.052 * height)) / (0.044 * height))
    z_low = smoothstep01((basis_co[:, 2] - (left_a[2] - 0.082 * height)) / (0.052 * height))
    z_high = smoothstep01(((left_a[2] + 0.092 * height) - basis_co[:, 2]) / (0.048 * height))
    arm_cut = smoothstep01((0.165 * height - np.abs(basis_co[:, 0])) / (0.048 * height))
    region_mask = front_mask * z_low * z_high * arm_cut

    w_sum = (wl + wr + 1e-12).astype(np.float32)
    vec = (wl / w_sum)[:, None] * (basis_co - left_a[None, :]) + (wr / w_sum)[:, None] * (basis_co - right_a[None, :])
    w = (np.minimum(1.0, wl + wr) * region_mask).astype(np.float32)
    w[w < 1e-4] = 0.0

    if mesh.shape_keys is not None:
        obj.shape_key_clear()
    obj.shape_key_add(name="Basis", from_mix=False)

    valid_pairs = None
    if mirror_idx is not None:
        ids = np.arange(nv, dtype=np.int32)
        m = mirror_idx
        ok = (m >= 0) & (m < nv)
        ok = ok & (m[np.where(ok, m, 0)] == ids) & (m > ids)
        valid_pairs = (ids[ok], m[ok])

    created: Dict[str, dict] = {}
    ordered_names: List[str] = []
    flat_disp = compute_flat_ribcage_disp(mesh, basis_co, left_a, right_a, radius, height)

    for name, label, scale_delta in PRESET_DEFS:
        sk = obj.shape_key_add(name=name, from_mix=False)
        sk.value = 0.0
        ordered_names.append(name)

        if name == "Size_0":
            disp = flat_disp.copy()
        else:
            disp = vec * (scale_delta * w[:, None])
            disp[:, 1] += (-scale_delta * 0.016 * height) * w
            disp[:, 2] += (-max(0.0, scale_delta) * 0.008 * height) * w

        max_mirror_diff = 0.0
        if valid_pairs is not None:
            ia, ib = valid_pairs
            dx = 0.5 * (disp[ia, 0] - disp[ib, 0])
            dy = 0.5 * (disp[ia, 1] + disp[ib, 1])
            dz = 0.5 * (disp[ia, 2] + disp[ib, 2])
            disp[ia, 0] = dx
            disp[ib, 0] = -dx
            disp[ia, 1] = dy
            disp[ib, 1] = dy
            disp[ia, 2] = dz
            disp[ib, 2] = dz
            diff_x = np.abs(disp[ia, 0] + disp[ib, 0])
            diff_y = np.abs(disp[ia, 1] - disp[ib, 1])
            diff_z = np.abs(disp[ia, 2] - disp[ib, 2])
            max_mirror_diff = float(max(diff_x.max(), diff_y.max(), diff_z.max())) if ia.size > 0 else 0.0

        new_co = basis_co + disp
        sk.data.foreach_set("co", new_co.ravel())
        disp_mag = np.linalg.norm(disp, axis=1)
        affected = int(np.count_nonzero(disp_mag > 1e-4 * height))
        created[name] = {
            "label": label,
            "scale_delta": scale_delta,
            "affected_vertices": affected,
            "mirror_max_diff": round(max_mirror_diff, 8),
        }
        print(f"[PRESETS] {name} ({label}): verts={affected}, mirror_max_diff={max_mirror_diff:.2e}")

    obj["size_presets_order"] = ", ".join(ordered_names)
    obj["size_presets_basis"] = "Size_4 (0.00 Basis)"
    bpy.context.scene["chibi_pipeline_note"] = "Strict mirror-locked Shape Keys: Size_0 (Flat) .. Size_4 (Basis) .. Size_8 (+0.40)"
    mesh.update()

    return {
        "height_units": round(height, 5),
        "left_anchor": [round(float(x), 5) for x in left_a],
        "right_anchor": [round(float(x), 5) for x in right_a],
        "radius_units": round(float(radius), 5),
        "blend_mode": "anisotropic_mirror_locked_gaussian_with_flat_ribcage",
        "preset_order": ordered_names,
        "presets": created,
    }


def setup_studio_world_and_lights(scene: bpy.types.Scene, target: Vector, height: float) -> None:
    if scene.world is None:
        scene.world = bpy.data.worlds.new("StudioWorld")
    world = scene.world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Color"].default_value = (0.24, 0.25, 0.29, 1.0)
    bg.inputs["Strength"].default_value = 0.48
    out = nt.nodes.new("ShaderNodeOutputWorld")
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])

    for o in list(bpy.data.objects):
        if o.type == "LIGHT" and o.name.startswith("PresetLight_"):
            bpy.data.objects.remove(o, do_unlink=True)

    s2 = max(height, 1e-3) ** 2
    specs = [
        ("PresetLight_Key", Vector((-0.92 * height, -1.32 * height, 0.62 * height)), 1.15 * height, 82.0 * s2, (1.0, 0.96, 0.91)),
        ("PresetLight_Fill", Vector((1.15 * height, -0.88 * height, 0.28 * height)), 1.45 * height, 34.0 * s2, (0.85, 0.92, 1.0)),
        ("PresetLight_Rim", Vector((0.60 * height, 1.18 * height, 0.82 * height)), 1.00 * height, 128.0 * s2, (0.98, 0.98, 1.0)),
        ("PresetLight_RimL", Vector((-0.65 * height, 1.12 * height, 0.72 * height)), 1.05 * height, 92.0 * s2, (0.95, 0.97, 1.0)),
        ("PresetLight_Top", Vector((0.0, -0.25 * height, 1.28 * height)), 1.30 * height, 28.0 * s2, (1.0, 0.98, 0.96)),
    ]
    for name, offset, size, energy, color in specs:
        ld = bpy.data.lights.new(name, type="AREA")
        ld.shape = "DISK"
        ld.size = size
        ld.energy = energy
        ld.color = color
        lo = bpy.data.objects.new(name, ld)
        scene.collection.objects.link(lo)
        lo.location = target + offset
        lo.rotation_euler = (target - lo.location).to_track_quat("-Z", "Y").to_euler()


def stitch_sheet_labeled(
    paths: List[Path],
    labels: List[str],
    out_path: Path,
    cols: int,
    rows: int,
    tile_w: int,
    tile_h: int,
    title: str = "",
    crop_portrait: bool = False,
) -> None:
    try:
        from PIL import Image, ImageDraw, ImageFont

        pad = 16
        header_h = 62 if title else 0
        canvas = Image.new(
            "RGB",
            (cols * tile_w + (cols + 1) * pad, header_h + rows * tile_h + (rows + 1) * pad),
            (30, 32, 38),
        )
        draw = ImageDraw.Draw(canvas)
        try:
            font_title = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 28)
            font_lbl = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 20)
        except Exception:
            font_title = font_lbl = ImageFont.load_default()

        if title:
            draw.text((pad + 4, 16), title, fill=(242, 244, 248), font=font_title)

        for idx, p in enumerate(paths):
            r, c = divmod(idx, cols)
            img = Image.open(p).convert("RGB")
            if crop_portrait:
                iw, ih = img.size
                cw = int(round(ih * (tile_w / tile_h)))
                x0 = max(0, (iw - cw) // 2)
                img = img.crop((x0, 0, x0 + cw, ih))
            img = img.resize((tile_w, tile_h), Image.Resampling.LANCZOS)
            px = pad + c * (tile_w + pad)
            py = header_h + pad + r * (tile_h + pad)
            canvas.paste(img, (px, py))
            if labels and idx < len(labels):
                lbl = labels[idx]
                bb = draw.textbbox((0, 0), lbl, font=font_lbl)
                lw = bb[2] - bb[0] + 22
                lh = bb[3] - bb[1] + 12
                draw.rounded_rectangle([px + 10, py + 10, px + 10 + lw, py + 10 + lh], radius=7, fill=(20, 22, 28))
                draw.text((px + 21, py + 15), lbl, fill=(246, 248, 252), font=font_lbl)

        canvas.save(out_path, compress_level=6)
        print(f"[PRESETS] Sheet saved (PIL): {out_path}")
        return
    except Exception as exc:
        print(f"[PRESETS] PIL fallback ({exc})")

    out_w, out_h = cols * tile_w, rows * tile_h
    buf = np.ones((out_h, out_w, 4), dtype=np.float32)
    buf[:, :, :3] = 0.14
    for idx, p in enumerate(paths):
        im = bpy.data.images.load(str(p), check_existing=False)
        im.scale(tile_w, tile_h)
        px = np.array(im.pixels[:], dtype=np.float32).reshape((tile_h, tile_w, 4))
        bpy.data.images.remove(im)
        r, c = divmod(idx, cols)
        y0 = (rows - 1 - r) * tile_h
        x0 = c * tile_w
        buf[y0:y0 + tile_h, x0:x0 + tile_w, :] = px
    out_img = bpy.data.images.new("FinalSheet", width=out_w, height=out_h, alpha=False)
    out_img.pixels.foreach_set(buf.ravel())
    out_img.filepath_raw = str(out_path)
    out_img.file_format = "PNG"
    out_img.save()
    bpy.data.images.remove(out_img)
    print(f"[PRESETS] Sheet saved (Blender): {out_path}")


def render_previews(obj: bpy.types.Object, preview_dir: Path, samples: int, res: int) -> None:
    preview_dir.mkdir(parents=True, exist_ok=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    try:
        scene.cycles.use_denoising = True
        scene.cycles.denoiser = "OPENIMAGEDENOISE"
    except Exception:
        pass
    try:
        scene.view_settings.view_transform = "AgX"
        scene.view_settings.look = "AgX - Medium High Contrast"
    except Exception:
        scene.view_settings.view_transform = "Filmic"
        scene.view_settings.look = "None"
    scene.view_settings.exposure = -0.15

    scene.render.resolution_x = scene.render.resolution_y = res
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.compression = 0
    scene.render.film_transparent = False

    corners = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
    xs = [c.x for c in corners]
    ys = [c.y for c in corners]
    zs = [c.z for c in corners]
    cx = 0.5 * (min(xs) + max(xs))
    cy = 0.5 * (min(ys) + max(ys))
    z_min, z_max = min(zs), max(zs)
    height = max(z_max - z_min, 1e-3)

    target = Vector((cx, cy, z_min + 0.67 * height))
    setup_studio_world_and_lights(scene, target, height)

    cam_d = bpy.data.cameras.new("PresetCam")
    cam_d.lens = 52.0
    cam_d.clip_start = 0.001 * height
    cam_d.clip_end = 100.0 * height
    cam_o = bpy.data.objects.new("PresetCam", cam_d)
    scene.collection.objects.link(cam_o)
    cam_o.location = Vector((cx - 0.36 * height, cy - 1.16 * height, z_min + 0.72 * height))
    cam_o.rotation_euler = (target - cam_o.location).to_track_quat("-Z", "Y").to_euler()
    scene.camera = cam_o

    keys = obj.data.shape_keys.key_blocks
    preset_paths: List[Path] = []
    preset_labels: List[str] = []
    for name, label, _ in PRESET_DEFS:
        for kb in keys:
            if kb.name != "Basis":
                kb.value = 0.0
        keys[name].value = 1.0
        p = preview_dir / f"{name}.png"
        scene.render.filepath = str(p)
        print(f"[PRESETS] Rendering {name}.png ({label}) @ {samples} spp ...")
        bpy.ops.render.render(write_still=True)
        preset_paths.append(p)
        preset_labels.append(f"{name} ({label})")

    stitch_sheet_labeled(
        preset_paths, preset_labels, preview_dir / "Size_0_to_8_sheet.png",
        cols=3, rows=3, tile_w=640, tile_h=640,
        title="Chibi Pretty — Size_0 (Flat) .. Size_8 (Final 3×3)",
        crop_portrait=False,
    )
    stitch_sheet_labeled(
        preset_paths, preset_labels, preview_dir / "Size_0_to_8_portrait_sheet.png",
        cols=3, rows=3, tile_w=480, tile_h=640,
        title="Chibi Pretty — Size_0 (Flat) .. Size_8 (Portrait 3×3)",
        crop_portrait=True,
    )

    for kb in keys:
        if kb.name != "Basis":
            kb.value = 0.0
    body_target = Vector((cx, cy, z_min + 0.50 * height))
    dist = 1.72 * height
    angles = [
        ("Front", Vector((cx, cy - dist, z_min + 0.52 * height))),
        ("3/4 Front", Vector((cx - 0.68 * dist, cy - 0.73 * dist, z_min + 0.54 * height))),
        ("Profile", Vector((cx - dist, cy, z_min + 0.52 * height))),
        ("Back", Vector((cx, cy + dist, z_min + 0.52 * height))),
    ]
    turn_paths: List[Path] = []
    turn_labels: List[str] = []
    for lbl, loc in angles:
        cam_o.location = loc
        cam_o.rotation_euler = (body_target - loc).to_track_quat("-Z", "Y").to_euler()
        p = preview_dir / f"_turn_{lbl.replace(' ', '_').replace('/', '_')}.png"
        scene.render.filepath = str(p)
        print(f"[TURNAROUND] Rendering {lbl} ...")
        bpy.ops.render.render(write_still=True)
        turn_paths.append(p)
        turn_labels.append(lbl)

    stitch_sheet_labeled(
        turn_paths, turn_labels, preview_dir / "Size_4_turnaround_4angles.png",
        cols=4, rows=1, tile_w=512, tile_h=512,
        title="Chibi Pretty — Size_4 (Basis) 4-Angle Turnaround",
        crop_portrait=False,
    )
    for p in turn_paths:
        try:
            p.unlink()
        except Exception:
            pass


def main() -> None:
    args = parse_args()
    if args.input:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.import_scene.gltf(filepath=args.input)

    body = pick_body_mesh(args.mesh_name)
    sym_meta = None
    mirror_idx = None
    if not args.no_symmetrize:
        sym_meta, mirror_idx = symmetrize_mesh_kdtree(body)
    mat_count = polish_materials(body)
    meta = add_ordered_mirror_shape_keys(body, args, mirror_idx)
    if sym_meta is not None:
        meta["symmetry"] = sym_meta
    meta["polished_materials"] = mat_count

    if args.preview_dir:
        render_previews(body, Path(args.preview_dir), args.samples, args.render_res)

    try:
        bpy.ops.file.pack_all()
    except Exception:
        pass

    out_blend = Path(args.out).resolve()
    out_blend.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(out_blend), compress=True)
    print(f"[PRESETS] Saved packed .blend: {out_blend}")

    if args.out_glb:
        out_glb = Path(args.out_glb).resolve()
        out_glb.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.export_scene.gltf(
            filepath=str(out_glb),
            export_format="GLB",
            export_yup=True,
            export_texcoords=True,
            export_normals=True,
            export_materials="EXPORT",
            export_morph=True,
            export_morph_normal=True,
            export_skins=True,
        )
        print(f"[PRESETS] Exported .glb with ordered Shape Keys: {out_glb}")

    meta_path = out_blend.with_suffix(".morphs.json")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[PRESETS] Metadata saved: {meta_path}")


if __name__ == "__main__":
    main()
