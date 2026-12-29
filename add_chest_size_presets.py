#!/usr/bin/env python3
"""
add_chest_size_presets.py
=========================
Stylized mannequin/figurine enhancer and Size_0..Size_7 Shape Key generator
for Blender 4.2 - 5.3+:
  1. Optional full-body bilateral L/R symmetrization (native mathutils.kdtree.KDTree).
  2. Smooth, harmonious, strictly symmetric Shape Keys (Size_0 .. Size_7) with
     continuous C-inf Gaussian blending across X=0 (zero seam/pinch) and
     anisotropic lateral/vertical falloff for balanced proportions on every preset.
  3. Subtle studio material/texture polish (AgX-friendly saturation/contrast,
     gentle SSS porcelain feel, soft coat, clean color spaces, normal strength).
  4. Full-headroom 3/4 studio camera auto-framed from real world bounding box,
     refined warm-slate studio backdrop, 3-point softbox lighting, and crisp 4x2 sheet.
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
from mathutils.kdtree import KDTree

PRESET_SCALES = {
    "Size_0": -0.34,
    "Size_1": -0.22,
    "Size_2": -0.11,
    "Size_3": 0.00,
    "Size_4": 0.10,
    "Size_5": 0.20,
    "Size_6": 0.30,
    "Size_7": 0.40,
}


def smoothstep01(t: np.ndarray) -> np.ndarray:
    t = np.clip(t, 0.0, 1.0)
    return (t * t * (3.0 - 2.0 * t)).astype(np.float32)


def parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    p = argparse.ArgumentParser(description="Enhance proportions, shading, and create Size_0..Size_7 Shape Keys")
    p.add_argument("--input", default="", help="Optional .glb/.gltf input (omit if opening .blend directly)")
    p.add_argument("--out", default="model_size_presets.blend", help="Output .blend path")
    p.add_argument("--out-glb", default="model_size_presets.glb", help="Output .glb path with morph targets")
    p.add_argument("--mesh-name", default="", help="Optional target mesh object name")
    p.add_argument("--anchor-x", type=float, default=0.0, help="Override L/R X offset from midline (0 = auto)")
    p.add_argument("--anchor-y", type=float, default=0.0, help="Override front anchor Y (0 = auto)")
    p.add_argument("--anchor-z", type=float, default=0.0, help="Override anchor Z (0 = auto)")
    p.add_argument("--radius", type=float, default=0.0, help="Override Gaussian influence radius (0 = auto from height)")
    p.add_argument("--no-symmetrize", action="store_true", help="Skip full-body L/R symmetrization pass")
    p.add_argument("--preview-dir", default="", help="Optional directory to render Size_0..Size_7 PNG previews")
    p.add_argument("--samples", type=int, default=48, help="Cycles samples for preview renders")
    p.add_argument("--render-res", type=int, default=960, help="Square resolution for preview renders")
    return p.parse_args(argv)


def pick_body_mesh(mesh_name: str) -> bpy.types.Object:
    if mesh_name and mesh_name in bpy.data.objects:
        return bpy.data.objects[mesh_name]
    meshes = [o for o in bpy.data.objects if o.type == "MESH" and len(o.data.vertices) > 0]
    if not meshes:
        raise RuntimeError("No non-empty mesh object found.")
    return sorted(meshes, key=lambda o: len(o.data.vertices), reverse=True)[0]


def symmetrize_mesh_kdtree(obj: bpy.types.Object) -> dict:
    mesh = obj.data
    nv = len(mesh.vertices)
    co = np.empty(nv * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", co)
    co = co.reshape((nv, 3))

    z_min, z_max = float(co[:, 2].min()), float(co[:, 2].max())
    height = max(z_max - z_min, 1e-6)
    tol = 0.008 * height

    kd = KDTree(nv)
    for i in range(nv):
        kd.insert((float(co[i, 0]), float(co[i, 1]), float(co[i, 2])), i)
    kd.balance()

    new_co = co.copy()
    matched = 0
    err_before = []

    for i in range(nv):
        x, y, z = float(co[i, 0]), float(co[i, 1]), float(co[i, 2])
        if abs(x) < 0.0005 * height:
            new_co[i, 0] = 0.0
            continue
        loc, idx, dist = kd.find((-x, y, z))
        if dist <= tol:
            matched += 1
            err_before.append(dist)
            mx = 0.5 * (abs(x) + abs(loc[0]))
            my = 0.5 * (y + loc[1])
            mz = 0.5 * (z + loc[2])
            new_co[i, 0] = mx if x > 0.0 else -mx
            new_co[i, 1] = my
            new_co[i, 2] = mz

    mesh.vertices.foreach_set("co", new_co.ravel())
    if hasattr(mesh, "polygons") and len(mesh.polygons) > 0:
        smooth_flags = np.ones(len(mesh.polygons), dtype=bool)
        mesh.polygons.foreach_set("use_smooth", smooth_flags)
    mesh.update()

    mean_before = float(np.mean(err_before)) if err_before else 0.0
    print(f"[SYMMETRY] matched={matched}/{nv}, mean_asym_before={mean_before:.5f} (height={height:.4f})")
    return {
        "matched_vertices": matched,
        "total_vertices": nv,
        "mean_asymmetry_before_units": round(mean_before, 6),
    }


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
                if is_color_tex:
                    try:
                        n.image.colorspace_settings.name = "sRGB"
                    except Exception:
                        pass
                else:
                    try:
                        n.image.colorspace_settings.name = "Non-Color"
                    except Exception:
                        pass
            elif n.type == "NORMAL_MAP" and "Strength" in n.inputs:
                n.inputs["Strength"].default_value = min(float(n.inputs["Strength"].default_value), 0.65)

        base_in = bsdf.inputs.get("Base Color")
        if base_in is not None and base_in.is_linked:
            src_sock = base_in.links[0].from_socket
            if src_sock.node.name != "StudioGrade_BC":
                hsv = nt.nodes.new("ShaderNodeHueSaturation")
                hsv.name = "StudioGrade_HSV"
                hsv.inputs["Hue"].default_value = 0.5
                hsv.inputs["Saturation"].default_value = 1.18
                hsv.inputs["Value"].default_value = 0.90

                bc = nt.nodes.new("ShaderNodeBrightContrast")
                bc.name = "StudioGrade_BC"
                bc.inputs["Bright"].default_value = -0.02
                bc.inputs["Contrast"].default_value = 0.08

                nt.links.new(src_sock, hsv.inputs["Color"])
                nt.links.new(hsv.outputs["Color"], bc.inputs["Color"])
                nt.links.new(bc.outputs["Color"], base_in)

        for sock_name, val in [
            ("Subsurface Weight", 0.16),
            ("Subsurface Scale", 0.015),
            ("Specular IOR Level", 0.48),
            ("Coat Weight", 0.12),
            ("Coat Roughness", 0.28),
        ]:
            if sock_name in bsdf.inputs and not bsdf.inputs[sock_name].is_linked:
                try:
                    bsdf.inputs[sock_name].default_value = val
                except Exception:
                    pass

        if "Subsurface Radius" in bsdf.inputs and not bsdf.inputs["Subsurface Radius"].is_linked:
            try:
                bsdf.inputs["Subsurface Radius"].default_value = (1.0, 0.48, 0.34)
            except Exception:
                pass

        rough_in = bsdf.inputs.get("Roughness")
        if rough_in is not None and not rough_in.is_linked:
            rough_in.default_value = 0.40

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


def add_symmetric_shape_keys(obj: bpy.types.Object, args: argparse.Namespace) -> dict:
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
    dl2 = (
        ((basis_co[:, 0] - left_a[0]) / sx) ** 2
        + ((basis_co[:, 1] - left_a[1]) / sy) ** 2
        + ((basis_co[:, 2] - left_a[2]) / sz) ** 2
    )
    dr2 = (
        ((basis_co[:, 0] - right_a[0]) / sx) ** 2
        + ((basis_co[:, 1] - right_a[1]) / sy) ** 2
        + ((basis_co[:, 2] - right_a[2]) / sz) ** 2
    )
    wl = np.exp(-0.5 * dl2).astype(np.float32)
    wr = np.exp(-0.5 * dr2).astype(np.float32)

    front_mask = smoothstep01((-basis_co[:, 1] - (left_a[1] + 0.052 * height)) / (0.044 * height))
    z_low = smoothstep01((basis_co[:, 2] - (left_a[2] - 0.082 * height)) / (0.052 * height))
    z_high = smoothstep01(((left_a[2] + 0.092 * height) - basis_co[:, 2]) / (0.048 * height))
    arm_cut = smoothstep01((0.165 * height - np.abs(basis_co[:, 0])) / (0.048 * height))
    region_mask = front_mask * z_low * z_high * arm_cut

    w_sum = (wl + wr + 1e-12).astype(np.float32)
    blend_l = (wl / w_sum)[:, None]
    blend_r = (wr / w_sum)[:, None]
    vec_l = basis_co - left_a[None, :]
    vec_r = basis_co - right_a[None, :]
    vec = blend_l * vec_l + blend_r * vec_r

    w_env = np.minimum(1.0, wl + wr).astype(np.float32)
    w = (w_env * region_mask).astype(np.float32)
    w[w < 1e-4] = 0.0

    if mesh.shape_keys is None:
        obj.shape_key_add(name="Basis", from_mix=False)

    created = {}
    for name, scale_delta in PRESET_SCALES.items():
        if name in mesh.shape_keys.key_blocks:
            obj.shape_key_remove(mesh.shape_keys.key_blocks[name])
        sk = obj.shape_key_add(name=name, from_mix=False)
        sk.value = 0.0

        disp = vec * (scale_delta * w[:, None])
        disp[:, 1] += (-scale_delta * 0.016 * height) * w
        disp[:, 2] += (-max(0.0, scale_delta) * 0.008 * height) * w

        new_co = basis_co + disp
        sk.data.foreach_set("co", new_co.ravel())
        affected = int(np.count_nonzero(w > 0.01))
        created[name] = {"scale_delta": scale_delta, "affected_vertices": affected}
        print(f"[PRESETS] Created {name}: delta={scale_delta:+.2f}, affected_verts={affected}")

    mesh.update()
    return {
        "height_units": round(height, 5),
        "left_anchor": [round(float(x), 5) for x in left_a],
        "right_anchor": [round(float(x), 5) for x in right_a],
        "radius_units": round(float(radius), 5),
        "blend_mode": "anisotropic_continuous_weighted_gaussian",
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
    bg.inputs["Color"].default_value = (0.34, 0.35, 0.39, 1.0)
    bg.inputs["Strength"].default_value = 0.55
    out = nt.nodes.new("ShaderNodeOutputWorld")
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])

    for o in list(bpy.data.objects):
        if o.type == "LIGHT" and o.name.startswith("PresetLight_"):
            bpy.data.objects.remove(o, do_unlink=True)

    s2 = max(height, 1e-3) ** 2
    specs = [
        ("PresetLight_Key", Vector((-0.90 * height, -1.30 * height, 0.62 * height)), 1.15 * height, 105.0 * s2, (1.0, 0.96, 0.91)),
        ("PresetLight_Fill", Vector((1.15 * height, -0.85 * height, 0.28 * height)), 1.45 * height, 42.0 * s2, (0.86, 0.92, 1.0)),
        ("PresetLight_Rim", Vector((0.60 * height, 1.18 * height, 0.82 * height)), 1.00 * height, 125.0 * s2, (0.98, 0.98, 1.0)),
        ("PresetLight_Top", Vector((0.0, -0.25 * height, 1.25 * height)), 1.30 * height, 38.0 * s2, (1.0, 0.98, 0.96)),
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


def build_contact_sheet(preview_dir: Path, names: list[str]) -> Path:
    cols, rows = 4, 2
    tile_w, tile_h = 512, 512
    sheet_path = preview_dir / "Size_0_to_7_sheet.png"

    try:
        from PIL import Image, ImageDraw
        canvas = Image.new("RGB", (cols * tile_w, rows * tile_h), (42, 44, 50))
        draw = ImageDraw.Draw(canvas)
        for idx, name in enumerate(names):
            r, c = divmod(idx, cols)
            img = Image.open(preview_dir / f"{name}.png").convert("RGB").resize((tile_w, tile_h), Image.Resampling.LANCZOS)
            x0, y0 = c * tile_w, r * tile_h
            canvas.paste(img, (x0, y0))
            draw.rectangle([x0 + 10, y0 + 10, x0 + 178, y0 + 38], fill=(22, 24, 30))
            draw.text((x0 + 18, y0 + 18), f"{name} ({PRESET_SCALES[name]:+.2f})", fill=(242, 244, 248))
        canvas.save(sheet_path, compress_level=6)
        print(f"[PRESETS] Contact sheet saved (PIL): {sheet_path}")
        return sheet_path
    except Exception as exc:
        print(f"[PRESETS] PIL unavailable ({exc}), building contact sheet via numpy/Blender...")

    out_w, out_h = cols * tile_w, rows * tile_h
    buf = np.ones((out_h, out_w, 4), dtype=np.float32)
    buf[:, :, :3] = 0.22
    for idx, name in enumerate(names):
        im = bpy.data.images.load(str(preview_dir / f"{name}.png"), check_existing=False)
        im.scale(tile_w, tile_h)
        px = np.array(im.pixels[:], dtype=np.float32).reshape((tile_h, tile_w, 4))
        bpy.data.images.remove(im)
        r, c = divmod(idx, cols)
        y0 = (rows - 1 - r) * tile_h
        x0 = c * tile_w
        buf[y0:y0 + tile_h, x0:x0 + tile_w, :] = px

    out_img = bpy.data.images.new("SizeSheet", width=out_w, height=out_h, alpha=False)
    out_img.pixels.foreach_set(buf.ravel())
    out_img.filepath_raw = str(sheet_path)
    out_img.file_format = "PNG"
    out_img.save()
    bpy.data.images.remove(out_img)
    print(f"[PRESETS] Contact sheet saved (Blender): {sheet_path}")
    return sheet_path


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
    scene.view_settings.exposure = 0.0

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
    cam_o.location = Vector((cx - 0.36 * height, cy - 1.15 * height, z_min + 0.72 * height))
    cam_o.rotation_euler = (target - cam_o.location).to_track_quat("-Z", "Y").to_euler()
    scene.camera = cam_o
    print(f"[PRESETS] Camera at {tuple(round(v, 3) for v in cam_o.location)} -> target {tuple(round(v, 3) for v in target)} (height={height:.3f})")

    keys = obj.data.shape_keys.key_blocks
    names = list(PRESET_SCALES.keys())
    for name in names:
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

    build_contact_sheet(preview_dir, names)


def main() -> None:
    args = parse_args()
    if args.input:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.import_scene.gltf(filepath=args.input)

    body = pick_body_mesh(args.mesh_name)
    sym_meta = None if args.no_symmetrize else symmetrize_mesh_kdtree(body)
    mat_count = polish_materials(body)
    meta = add_symmetric_shape_keys(body, args)
    if sym_meta is not None:
        meta["symmetry"] = sym_meta
    meta["polished_materials"] = mat_count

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
