#!/usr/bin/env python3
"""
add_chest_size_presets.py
=========================
Adds 8 symmetric, switchable Shape Keys (Morph Targets: Size_0 .. Size_7)
for stylized mannequin upper-torso proportions inside Blender 4.2 - 5.3+.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Tuple

import bpy
import numpy as np
from mathutils import Vector

PRESET_SCALES = {
    "Size_0": -0.38,
    "Size_1": -0.24,
    "Size_2": -0.12,
    "Size_3": 0.00,
    "Size_4": 0.13,
    "Size_5": 0.26,
    "Size_6": 0.40,
    "Size_7": 0.55,
}


def parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    p = argparse.ArgumentParser(description="Create symmetric Size_0..Size_7 Shape Keys")
    p.add_argument("--input", default="", help="Optional .glb/.gltf input (omit if opening .blend directly)")
    p.add_argument("--out", default="model_size_presets.blend", help="Output .blend path")
    p.add_argument("--out-glb", default="model_size_presets.glb", help="Output .glb path with morph targets")
    p.add_argument("--mesh-name", default="", help="Optional target mesh object name")
    p.add_argument("--anchor-x", type=float, default=0.0, help="Override L/R X offset from midline (0 = auto)")
    p.add_argument("--anchor-y", type=float, default=0.0, help="Override front anchor Y (0 = auto)")
    p.add_argument("--anchor-z", type=float, default=0.0, help="Override anchor Z (0 = auto)")
    p.add_argument("--radius", type=float, default=0.0, help="Override Gaussian influence radius (0 = auto from height)")
    p.add_argument("--preview-dir", default="", help="Optional directory to render Size_0..Size_7 PNG previews")
    p.add_argument("--samples", type=int, default=32, help="Cycles samples for optional preview renders")
    p.add_argument("--render-res", type=int, default=800, help="Square resolution for optional preview renders")
    return p.parse_args(argv)


def pick_body_mesh(mesh_name: str) -> bpy.types.Object:
    if mesh_name and mesh_name in bpy.data.objects:
        return bpy.data.objects[mesh_name]
    meshes = [o for o in bpy.data.objects if o.type == "MESH" and len(o.data.vertices) > 0]
    if not meshes:
        raise RuntimeError("No non-empty mesh object found.")
    return sorted(meshes, key=lambda o: len(o.data.vertices), reverse=True)[0]


def detect_anchors(co: np.ndarray, args: argparse.Namespace) -> Tuple[np.ndarray, np.ndarray, float, float]:
    z_min, z_max = float(co[:, 2].min()), float(co[:, 2].max())
    height = max(z_max - z_min, 1e-6)
    z_norm = (co[:, 2] - z_min) / height

    band = (z_norm > 0.56) & (z_norm < 0.77) & (co[:, 1] < 0.0) & (np.abs(co[:, 0]) > 0.008 * height) & (np.abs(co[:, 0]) < 0.16 * height)
    pts = co[band]
    if pts.shape[0] < 50:
        cx = args.anchor_x if args.anchor_x > 0 else 0.055 * height
        cy = args.anchor_y if args.anchor_y != 0 else -0.060 * height
        cz = args.anchor_z if args.anchor_z > 0 else z_min + 0.66 * height
    else:
        left_pts = pts[pts[:, 0] > 0.0]
        y_thr = float(np.percentile(left_pts[:, 1], 3.0))
        apex = left_pts[left_pts[:, 1] <= y_thr]
        cx = args.anchor_x if args.anchor_x > 0 else float(apex[:, 0].mean())
        cy = args.anchor_y if args.anchor_y != 0 else float(apex[:, 1].mean()) + 0.032 * height
        cz = args.anchor_z if args.anchor_z > 0 else float(apex[:, 2].mean())

    radius = args.radius if args.radius > 0 else 0.095 * height
    left_anchor = np.array([cx, cy, cz], dtype=np.float32)
    right_anchor = np.array([-cx, cy, cz], dtype=np.float32)
    return left_anchor, right_anchor, radius, height


def add_symmetric_shape_keys(obj: bpy.types.Object, args: argparse.Namespace) -> dict:
    mesh = obj.data
    nv = len(mesh.vertices)
    basis_co = np.empty(nv * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", basis_co)
    basis_co = basis_co.reshape((nv, 3))

    left_a, right_a, radius, height = detect_anchors(basis_co, args)
    print(f"[PRESETS] height={height:.4f}m | L={left_a.tolist()} | R={right_a.tolist()} | radius={radius:.4f}m")

    dl2 = np.sum((basis_co - left_a[None, :]) ** 2, axis=1)
    dr2 = np.sum((basis_co - right_a[None, :]) ** 2, axis=1)
    wl = np.exp(-dl2 / (2.0 * radius * radius)).astype(np.float32)
    wr = np.exp(-dr2 / (2.0 * radius * radius)).astype(np.float32)

    front_mask = np.clip((-basis_co[:, 1] - (left_a[1] + 0.055 * height)) / (0.045 * height), 0.0, 1.0)
    z_low = np.clip((basis_co[:, 2] - (left_a[2] - 0.11 * height)) / (0.05 * height), 0.0, 1.0)
    z_high = np.clip(((left_a[2] + 0.10 * height) - basis_co[:, 2]) / (0.05 * height), 0.0, 1.0)
    arm_cut = np.clip((0.18 * height - np.abs(basis_co[:, 0])) / (0.05 * height), 0.0, 1.0)
    region_mask = front_mask * z_low * z_high * arm_cut

    use_left = (wl >= wr)[:, None]
    anchor_per_v = np.where(use_left, left_a[None, :], right_a[None, :])
    w = (np.maximum(wl, wr) * region_mask).astype(np.float32)
    w[w < 1e-3] = 0.0

    if mesh.shape_keys is None:
        obj.shape_key_add(name="Basis", from_mix=False)

    created = {}
    vec = basis_co - anchor_per_v
    for name, scale_delta in PRESET_SCALES.items():
        if name in mesh.shape_keys.key_blocks:
            obj.shape_key_remove(mesh.shape_keys.key_blocks[name])
        sk = obj.shape_key_add(name=name, from_mix=False)
        sk.value = 0.0

        disp = vec * (scale_delta * w[:, None])
        disp[:, 1] += (-scale_delta * 0.018 * height) * w
        disp[:, 2] += (-max(0.0, scale_delta) * 0.012 * height) * w

        new_co = basis_co + disp
        sk.data.foreach_set("co", new_co.ravel())
        affected = int(np.count_nonzero(w > 0.01))
        created[name] = {"scale_delta": scale_delta, "affected_vertices": affected}
        print(f"[PRESETS] Created {name}: delta={scale_delta:+.2f}, affected_verts={affected}")

    mesh.update()
    return {
        "height_m": round(height, 5),
        "left_anchor": [round(float(x), 5) for x in left_a],
        "right_anchor": [round(float(x), 5) for x in right_a],
        "radius_m": round(float(radius), 5),
        "presets": created,
    }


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
    scene.render.resolution_x = scene.render.resolution_y = res
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.compression = 0

    if scene.camera is None:
        cam_d = bpy.data.cameras.new("PresetCam")
        cam_d.lens = 55.0
        cam_o = bpy.data.objects.new("PresetCam", cam_d)
        scene.collection.objects.link(cam_o)
        cam_o.location = Vector((-0.28, -1.05, 0.56))
        cam_o.rotation_euler = (Vector((0.0, 0.0, 0.51)) - cam_o.location).to_track_quat("-Z", "Y").to_euler()
        scene.camera = cam_o

    keys = obj.data.shape_keys.key_blocks
    for name in PRESET_SCALES:
        for kb in keys:
            if kb.name != "Basis":
                kb.value = 0.0
        keys[name].value = 1.0
        scene.render.filepath = str(preview_dir / f"{name}.png")
        print(f"[PRESETS] Rendering {name}.png ...")
        bpy.ops.render.render(write_still=True)

    for kb in keys:
        if kb.name != "Basis":
            kb.value = 0.0


def main() -> None:
    args = parse_args()
    if args.input:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.import_scene.gltf(filepath=args.input)

    body = pick_body_mesh(args.mesh_name)
    meta = add_symmetric_shape_keys(body, args)

    if args.preview_dir:
        render_previews(body, Path(args.preview_dir), args.samples, args.render_res)

    out_blend = Path(args.out).resolve()
    out_blend.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(out_blend))
    print(f"[PRESETS] Saved .blend: {out_blend}")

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
        print(f"[PRESETS] Exported .glb with Shape Keys: {out_glb}")

    meta_path = out_blend.with_suffix(".morphs.json")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[PRESETS] Metadata saved: {meta_path}")


if __name__ == "__main__":
    main()
