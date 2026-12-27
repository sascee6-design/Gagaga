#!/usr/bin/env python3
"""Chibi Pretty S1 — standalone technical mannequin remaster pipeline.

Run with Blender, not system Python:

  blender --background --factory-startup -noaudio --python-exit-code 1 \
    --python scripts/remaster_chibi.py -- \
    --input source/Chibi_pretty.glb --out-dir dist --texture-size 8192

The script deliberately performs non-sexualized mannequin work only. It does
not add or refine intimate anatomy. It also does not claim that deterministic
geometry processing replaces an artist's sculpt or production skinning pass.

No repository helper modules and no pip packages are required. NumPy is the
build shipped with Blender. All generated reports are written before a failed
validation raises an exception, so CI never silently publishes a broken asset.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import shutil
import struct
import sys
import time
import traceback
import urllib.request
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Sequence

import bpy
import bmesh
import numpy as np
from mathutils import Vector

VERSION_DEFAULT = "0.0.0.0.0.0-s1"
ASSET_NAME = "Chibi_pretty_s1"
SOURCE_URL_DEFAULT = (
    "https://github.com/sascee6-design/Gagaga/releases/download/"
    "v0.2.0/Chibi_pretty.glb"
)


# ---------------------------------------------------------------------------
# General utilities
# ---------------------------------------------------------------------------
def log(message: str) -> None:
    print(f"[S1 {time.strftime('%H:%M:%S')}] {message}", flush=True)


def parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default=SOURCE_URL_DEFAULT)
    parser.add_argument("--out-dir", default="dist")
    parser.add_argument("--version", default=VERSION_DEFAULT)
    parser.add_argument("--target-height", type=float, default=0.768, help="Height in metres")
    parser.add_argument("--texture-size", type=int, default=8192)
    parser.add_argument("--smooth-factor", type=float, default=0.32)
    parser.add_argument("--smooth-iterations", type=int, default=4)
    parser.add_argument("--subdivision-export", type=int, default=1)
    parser.add_argument("--subdivision-render", type=int, default=2)
    parser.add_argument("--preview-subdivision", type=int, default=1)
    parser.add_argument("--weight-smoothing", type=int, default=2)
    parser.add_argument("--preview-samples", type=int, default=64)
    parser.add_argument("--preview-width", type=int, default=1400)
    parser.add_argument("--skip-previews", action="store_true")
    parser.add_argument("--allow-untextured", action="store_true")
    args = parser.parse_args(argv)
    if not args.version or any(ch.isspace() for ch in args.version):
        parser.error("--version must be a non-empty tag-safe string")
    if args.target_height <= 0:
        parser.error("--target-height must be positive")
    if args.texture_size < 256:
        parser.error("--texture-size must be at least 256")
    if not 0 <= args.smooth_factor <= 1:
        parser.error("--smooth-factor must be in [0, 1]")
    if not 0 <= args.smooth_iterations <= 20:
        parser.error("--smooth-iterations must be in [0, 20]")
    if (not 0 <= args.subdivision_export <= 3 or not 0 <= args.subdivision_render <= 4
            or not 0 <= args.preview_subdivision <= 3):
        parser.error("Subdivision levels are export 0..3, render 0..4 and preview 0..3")
    if not 0 <= args.weight_smoothing <= 6:
        parser.error("--weight-smoothing must be in [0, 6]")
    if args.preview_samples < 1 or args.preview_width < 256:
        parser.error("Preview samples/width are too small")
    return args


def texture_tag(size: int) -> str:
    return f"{size // 1024}k" if size >= 1024 and size % 1024 == 0 else f"{size}px"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def download(url: str, destination: Path) -> None:
    log(f"Downloading source: {url}")
    request = urllib.request.Request(url, headers={"User-Agent": "Chibi-S1-Remaster/1.0"})
    with urllib.request.urlopen(request, timeout=90) as response, destination.open("wb") as output:
        shutil.copyfileobj(response, output, length=8 * 1024 * 1024)
    if destination.stat().st_size < 1024:
        raise RuntimeError("Downloaded source is unexpectedly small")


def ensure_collection(name: str) -> bpy.types.Collection:
    collection = bpy.data.collections.get(name)
    if collection is None:
        collection = bpy.data.collections.new(name)
        bpy.context.scene.collection.children.link(collection)
    return collection


def move_to_collection(obj: bpy.types.Object, collection: bpy.types.Collection) -> None:
    for previous in list(obj.users_collection):
        previous.objects.unlink(obj)
    collection.objects.link(obj)


def select_only(objects: Sequence[bpy.types.Object], active: bpy.types.Object | None = None) -> None:
    bpy.ops.object.select_all(action="DESELECT")
    for obj in objects:
        obj.hide_set(False)
        obj.select_set(True)
    if active is not None:
        bpy.context.view_layer.objects.active = active


def supported_options(operator, options: dict) -> dict:
    """Filter exporter options across Blender 4.x without hiding call errors."""
    properties = operator.get_rna_type().properties
    return {key: value for key, value in options.items() if key in properties}


def world_vertices(obj: bpy.types.Object) -> np.ndarray:
    values = np.empty(len(obj.data.vertices) * 3, dtype=np.float64)
    obj.data.vertices.foreach_get("co", values)
    values = values.reshape((-1, 3))
    matrix = np.asarray(obj.matrix_world, dtype=np.float64)
    return values @ matrix[:3, :3].T + matrix[:3, 3]


def mesh_counts(obj: bpy.types.Object) -> dict:
    obj.data.calc_loop_triangles()
    return {
        "vertices": len(obj.data.vertices),
        "edges": len(obj.data.edges),
        "polygons": len(obj.data.polygons),
        "triangles": len(obj.data.loop_triangles),
        "uv_layers": len(obj.data.uv_layers),
        "materials": len(obj.data.materials),
    }


def set_node_input(node: bpy.types.Node, names: Iterable[str], value) -> str | None:
    for name in names:
        socket = node.inputs.get(name)
        if socket is not None:
            socket.default_value = value
            return name
    return None


# ---------------------------------------------------------------------------
# Source import, normalization and geometry
# ---------------------------------------------------------------------------
def reset_scene() -> None:
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    for collection in list(bpy.data.collections):
        if collection.name != "Collection":
            bpy.data.collections.remove(collection)
    default = bpy.data.collections.get("Collection")
    if default is not None:
        bpy.data.collections.remove(default)


def import_source(source: Path) -> bpy.types.Object:
    reset_scene()
    suffix = source.suffix.lower()
    log(f"Importing {source.name} ({source.stat().st_size / 1024**2:.1f} MiB)")
    if suffix == ".blend":
        bpy.ops.wm.open_mainfile(filepath=str(source))
    elif suffix in {".glb", ".gltf"}:
        bpy.ops.import_scene.gltf(filepath=str(source))
    elif suffix == ".stl":
        if hasattr(bpy.ops.wm, "stl_import"):
            bpy.ops.wm.stl_import(filepath=str(source))
        else:
            bpy.ops.import_mesh.stl(filepath=str(source))
    else:
        raise ValueError(f"Unsupported source format: {suffix}")

    meshes = [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]
    if not meshes:
        raise RuntimeError("Source contains no mesh objects")
    # The S1 mannequin is intentionally one continuous export surface. The
    # untouched source remains separately archived later in the Blend file.
    select_only(meshes, active=max(meshes, key=lambda obj: len(obj.data.vertices)))
    if len(meshes) > 1:
        bpy.ops.object.join()
    obj = bpy.context.view_layer.objects.active
    for extra in list(bpy.context.scene.objects):
        if extra != obj and extra.type != "MESH":
            bpy.data.objects.remove(extra, do_unlink=True)
    obj.name = ASSET_NAME
    obj.data.name = f"{ASSET_NAME}_base_mesh"
    for modifier in list(obj.modifiers):
        obj.modifiers.remove(modifier)
    obj.parent = None
    obj.matrix_world.identity()
    bpy.context.view_layer.update()
    return obj


def normalize_mesh(obj: bpy.types.Object, target_height: float) -> dict:
    # Bake arbitrary import transforms into vertex coordinates first.
    points = world_vertices(obj)
    obj.matrix_world.identity()
    obj.data.vertices.foreach_set("co", points.astype(np.float32).ravel())
    obj.data.update()
    minimum = points.min(axis=0)
    maximum = points.max(axis=0)
    height = float(maximum[2] - minimum[2])
    if height <= 0:
        raise RuntimeError("Source mesh has zero height")
    scale = target_height / height
    translation = np.array([
        -(minimum[0] + maximum[0]) * 0.5 * scale,
        0.0,
        -minimum[2] * scale,
    ])
    normalized = points * scale + translation
    obj.data.vertices.foreach_set("co", normalized.astype(np.float32).ravel())
    obj.data.update()
    bpy.context.view_layer.update()
    result = {
        "source_bbox_min": minimum.tolist(),
        "source_bbox_max": maximum.tolist(),
        "source_height": height,
        "uniform_scale": scale,
        "translation_after_scale": translation.tolist(),
        "target_height_m": target_height,
        "ground_z": 0.0,
        "center_x": 0.0,
    }
    log(f"Normalized height {height:.5f} → {target_height:.5f} m; scale {scale:.8f}")
    return result


def recalculate_and_smooth(obj: bpy.types.Object, args: argparse.Namespace) -> None:
    log("Recalculating manifold face orientation and enabling smooth shading")
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()
    smooth = np.ones(len(obj.data.polygons), dtype=bool)
    obj.data.polygons.foreach_set("use_smooth", smooth)
    if args.smooth_iterations:
        modifier = obj.modifiers.new("S1_surface_relaxation", "SMOOTH")
        modifier.factor = args.smooth_factor
        modifier.iterations = args.smooth_iterations
    subdivision = obj.modifiers.new("S1_quality_subdivision", "SUBSURF")
    subdivision.subdivision_type = "CATMULL_CLARK"
    subdivision.levels = args.subdivision_export
    subdivision.render_levels = args.subdivision_render
    subdivision.quality = 3
    if hasattr(subdivision, "uv_smooth"):
        subdivision.uv_smooth = "PRESERVE_CORNERS"
    subdivision.show_only_control_edges = True


def archive_source(obj: bpy.types.Object) -> bpy.types.Object:
    collection = ensure_collection("99_SOURCE_archive_hidden")
    archive = obj.copy()
    archive.data = obj.data.copy()
    archive.name = "SOURCE_unmodified_normalized_geometry"
    archive.data.name = "SOURCE_normalized_mesh"
    for modifier in list(archive.modifiers):
        archive.modifiers.remove(modifier)
    archive.parent = None
    archive.vertex_groups.clear()
    collection.objects.link(archive)
    archive.hide_render = True
    archive.hide_set(True)
    collection.hide_render = True
    collection.hide_viewport = True
    return archive


# ---------------------------------------------------------------------------
# Lossless source texture handling and high-quality mannequin skin shader
# ---------------------------------------------------------------------------
def texture_role_name(name: str) -> str | None:
    normalized = name.lower().replace("-", "_")
    if "normal" in normalized:
        return "normal"
    if "roughness" in normalized or "metallic" in normalized or "orm" in normalized:
        return "orm"
    if "basecolor" in normalized or "base_color" in normalized or "albedo" in normalized:
        return "basecolor"
    return None


def image_role(image: bpy.types.Image) -> str | None:
    return texture_role_name(image.name)


def extract_embedded_glb_pngs(source: Path, work_dir: Path, texture_size: int) -> dict:
    """Copy source PNG bufferViews directly, preserving every compressed byte."""
    if source.suffix.lower() != ".glb":
        return {}
    extracted = {}
    with source.open("rb") as handle:
        header = handle.read(20)
        if len(header) != 20 or header[:4] != b"glTF":
            raise RuntimeError("Source GLB header is invalid")
        json_length = struct.unpack_from("<I", header, 12)[0]
        document = json.loads(handle.read(json_length).decode("utf-8"))
        bin_length, bin_type = struct.unpack("<II", handle.read(8))
        if bin_type != 0x004E4942:
            return {}
        bin_offset = handle.tell()
        for image in document.get("images", []):
            role = texture_role_name(image.get("name", ""))
            if not role or role in extracted or "bufferView" not in image:
                continue
            view = document["bufferViews"][image["bufferView"]]
            offset = bin_offset + view.get("byteOffset", 0)
            length = view["byteLength"]
            handle.seek(offset)
            signature = handle.read(24)
            if signature[:8] != b"\x89PNG\r\n\x1a\n":
                continue
            width, height = struct.unpack_from(">II", signature, 16)
            if width != texture_size or height != texture_size:
                raise RuntimeError(
                    f"Embedded {image.get('name')} is {width}x{height}, expected {texture_size}; "
                    "no upscaling is performed"
                )
            work_dir.mkdir(parents=True, exist_ok=True)
            output = work_dir / f"source_{role}_{texture_tag(texture_size)}.png"
            digest = hashlib.sha256()
            remaining = length
            handle.seek(offset)
            with output.open("wb") as destination:
                while remaining:
                    block = handle.read(min(8 * 1024 * 1024, remaining))
                    if not block:
                        raise RuntimeError("Unexpected end of embedded source PNG")
                    destination.write(block)
                    digest.update(block)
                    remaining -= len(block)
            extracted[role] = {
                "path": output,
                "width": width,
                "height": height,
                "sha256": digest.hexdigest(),
                "source_image_name": image.get("name"),
            }
    if extracted:
        log(f"Extracted {len(extracted)} byte-identical PNG bufferViews from source GLB")
    return extracted


def collect_and_export_textures(args: argparse.Namespace, directory: Path, embedded_sources: dict) -> dict:
    directory.mkdir(parents=True, exist_ok=True)
    found: dict[str, bpy.types.Image] = {}
    for image in bpy.data.images:
        if image.type in {"RENDER_RESULT", "COMPOSITING"} or not image.size[0]:
            continue
        role = image_role(image)
        if role and role not in found:
            found[role] = image
    log("Texture candidates: " + ", ".join(f"{role}={image.name} {tuple(image.size)}" for role, image in found.items()))
    if not found and not args.allow_untextured:
        raise RuntimeError("No recognized PBR images. Use --allow-untextured only for a neutral clay base")

    records = {}
    resolutions_ok = bool(found)
    for role, image in found.items():
        width, height = int(image.size[0]), int(image.size[1])
        matches = width == args.texture_size and height == args.texture_size
        resolutions_ok = resolutions_ok and matches
        if not matches and not args.allow_untextured:
            raise RuntimeError(
                f"{image.name} is {width}x{height}, not requested {args.texture_size}; "
                "the pipeline will not upscale it and call it a new 8K master"
            )
        image.colorspace_settings.name = "sRGB" if role == "basecolor" else "Non-Color"
        path = directory / f"{ASSET_NAME}_{role}_{texture_tag(args.texture_size)}.png"
        embedded = embedded_sources.get(role)
        image.file_format = "PNG"
        image.filepath_raw = str(path)
        if embedded:
            if embedded["width"] != width or embedded["height"] != height:
                raise RuntimeError(f"Blender/source dimensions differ for {image.name}")
            shutil.copyfile(embedded["path"], path)
            extraction = "embedded_source_png_bytes"
            source_sha256 = embedded["sha256"]
        else:
            # Blend/STL/external-image fallback: pixels are saved losslessly,
            # but no claim is made that compressed bytes match another source.
            image.save()
            extraction = "blender_lossless_png_save"
            source_sha256 = sha256(path)
        image.reload()
        image.pack()
        records[role] = {
            "source_name": image.name,
            "file": str(path.relative_to(args.out_dir)),
            "width": width,
            "height": height,
            "requested_resolution": matches,
            "packed_in_blend": True,
            "colorspace": image.colorspace_settings.name,
            "extraction": extraction,
            "png_sha256": source_sha256,
            "byte_identical_to_embedded_source": bool(embedded),
        }
    if not found:
        resolutions_ok = False
    return {
        "requested_size": args.texture_size,
        "all_requested_resolution": resolutions_ok,
        "maps": records,
        "all_byte_identical_to_embedded_source": bool(records) and all(
            record["byte_identical_to_embedded_source"] for record in records.values()
        ),
        "upscaled": False,
        "note": "Embedded GLB PNG bytes are copied directly. Other formats use lossless PNG saving. SSS and micro-bump are procedural and are not represented as fake new 8K scans.",
    }


def build_skin_material(obj: bpy.types.Object, texture_dir: Path, height: float, texture_size: int) -> tuple[bpy.types.Material, dict]:
    material = bpy.data.materials.new("Chibi_S1_satin_skin")
    material.use_nodes = True
    nodes = material.node_tree.nodes
    links = material.node_tree.links
    nodes.clear()
    output = nodes.new("ShaderNodeOutputMaterial")
    output.location = (820, 80)
    principled = nodes.new("ShaderNodeBsdfPrincipled")
    principled.location = (500, 80)
    principled.label = "Restrained skin SSS · no chalky sheen"
    links.new(principled.outputs["BSDF"], output.inputs["Surface"])

    settings = {
        "subsurface_weight": 0.14,
        "subsurface_scale_m": height * 0.004,
        "subsurface_radius_rgb": [1.0, 0.44, 0.24],
        "ior": 1.43,
        "specular_ior_level": 0.30,
        "sheen_weight": 0.025,
        "coat_weight": 0.015,
        "micro_bump_strength": 0.16,
        "micro_bump_distance_m": height * 0.000015,
        "normal_strength": 0.46,
        "roughness_range": [0.34, 0.58],
    }
    set_node_input(principled, ["Metallic"], 0.0)
    set_node_input(principled, ["Roughness"], 0.48)
    set_node_input(principled, ["IOR"], settings["ior"])
    set_node_input(principled, ["Specular IOR Level", "Specular"], settings["specular_ior_level"])
    set_node_input(principled, ["Subsurface Weight", "Subsurface"], settings["subsurface_weight"])
    set_node_input(principled, ["Subsurface Radius"], settings["subsurface_radius_rgb"])
    set_node_input(principled, ["Subsurface Scale"], settings["subsurface_scale_m"])
    set_node_input(principled, ["Subsurface IOR"], 1.4)
    set_node_input(principled, ["Sheen Weight", "Sheen"], settings["sheen_weight"])
    set_node_input(principled, ["Sheen Roughness"], 0.65)
    set_node_input(principled, ["Coat Weight", "Clearcoat"], settings["coat_weight"])
    set_node_input(principled, ["Coat Roughness", "Clearcoat Roughness"], 0.45)
    if hasattr(principled, "subsurface_method"):
        principled.subsurface_method = "RANDOM_WALK"

    paths = {
        "basecolor": texture_dir / f"{ASSET_NAME}_basecolor_{texture_tag(texture_size)}.png",
        "normal": texture_dir / f"{ASSET_NAME}_normal_{texture_tag(texture_size)}.png",
        "orm": texture_dir / f"{ASSET_NAME}_orm_{texture_tag(texture_size)}.png",
    }
    images = {}
    for role, path in paths.items():
        if path.is_file():
            image = bpy.data.images.load(str(path), check_existing=True)
            image.colorspace_settings.name = "sRGB" if role == "basecolor" else "Non-Color"
            image.pack()
            images[role] = image

    if "basecolor" in images:
        texture = nodes.new("ShaderNodeTexImage")
        texture.name = "S1_BASECOLOR_8K"
        texture.label = "Original lossless 8K base color"
        texture.location = (-620, 400)
        texture.image = images["basecolor"]
        links.new(texture.outputs["Color"], principled.inputs["Base Color"])
    else:
        set_node_input(principled, ["Base Color"], (0.62, 0.43, 0.34, 1.0))

    normal_map = None
    if "normal" in images:
        texture = nodes.new("ShaderNodeTexImage")
        texture.name = "S1_NORMAL_8K"
        texture.location = (-620, 40)
        texture.image = images["normal"]
        normal_map = nodes.new("ShaderNodeNormalMap")
        normal_map.name = "S1_NORMAL_MAP"
        normal_map.location = (-160, 20)
        normal_map.inputs["Strength"].default_value = settings["normal_strength"]
        links.new(texture.outputs["Color"], normal_map.inputs["Color"])

    separate = None
    if "orm" in images:
        texture = nodes.new("ShaderNodeTexImage")
        texture.name = "S1_ORM_8K"
        texture.label = "R: occlusion · G: roughness · B: metallic"
        texture.location = (-620, -300)
        texture.image = images["orm"]
        separate = nodes.new("ShaderNodeSeparateColor")
        separate.name = "S1_ORM_CHANNELS"
        separate.location = (-360, -280)
        links.new(texture.outputs["Color"], separate.inputs["Color"])
        roughness = nodes.new("ShaderNodeMapRange")
        roughness.name = "S1_ROUGHNESS_RANGE"
        roughness.location = (20, -220)
        roughness.inputs["From Min"].default_value = 0.0
        roughness.inputs["From Max"].default_value = 1.0
        roughness.inputs["To Min"].default_value = settings["roughness_range"][0]
        roughness.inputs["To Max"].default_value = settings["roughness_range"][1]
        links.new(separate.outputs["Green"], roughness.inputs["Value"])
        links.new(roughness.outputs["Result"], principled.inputs["Roughness"])

    # Procedural microdetail is intentionally tiny and resolution-independent.
    # It is not advertised as a newly photographed or hand-painted 8K map.
    coordinates = nodes.new("ShaderNodeTexCoord")
    coordinates.location = (-900, -610)
    noise = nodes.new("ShaderNodeTexNoise")
    noise.name = "S1_MICRO_DERMAL_NOISE"
    noise.location = (-620, -610)
    noise.inputs["Scale"].default_value = 1800.0
    noise.inputs["Detail"].default_value = 2.0
    noise.inputs["Roughness"].default_value = 0.62
    links.new(coordinates.outputs["Generated"], noise.inputs["Vector"])
    bump = nodes.new("ShaderNodeBump")
    bump.name = "S1_MICRO_BUMP"
    bump.location = (240, -30)
    bump.inputs["Strength"].default_value = settings["micro_bump_strength"]
    bump.inputs["Distance"].default_value = settings["micro_bump_distance_m"]
    links.new(noise.outputs["Fac"], bump.inputs["Height"])
    if normal_map:
        links.new(normal_map.outputs["Normal"], bump.inputs["Normal"])
    links.new(bump.outputs["Normal"], principled.inputs["Normal"])

    obj.data.materials.clear()
    obj.data.materials.append(material)
    for polygon in obj.data.polygons:
        polygon.material_index = 0
    return material, settings


def gltf_shader_links(material: bpy.types.Material, export_mode: bool) -> None:
    """Use exporter-readable direct links only while writing GLB.

    The richer procedural SSS/micro-bump shader is restored before the final
    Blend save. Direct normal/ORM links avoid silent texture loss in glTF.
    """
    nodes = material.node_tree.nodes
    links = material.node_tree.links
    principled = next(node for node in nodes if node.type == "BSDF_PRINCIPLED")
    normal_socket = principled.inputs["Normal"]
    roughness_socket = principled.inputs["Roughness"]
    for socket in (normal_socket, roughness_socket):
        for link in list(socket.links):
            links.remove(link)
    if export_mode:
        normal = nodes.get("S1_NORMAL_MAP")
        if normal:
            links.new(normal.outputs["Normal"], normal_socket)
        separate = nodes.get("S1_ORM_CHANNELS")
        if separate:
            links.new(separate.outputs["Green"], roughness_socket)
        else:
            roughness_socket.default_value = 0.48
    else:
        bump = nodes.get("S1_MICRO_BUMP")
        if bump:
            links.new(bump.outputs["Normal"], normal_socket)
        roughness = nodes.get("S1_ROUGHNESS_RANGE")
        if roughness:
            links.new(roughness.outputs["Result"], roughness_socket)
        else:
            roughness_socket.default_value = 0.48


# ---------------------------------------------------------------------------
# Humanoid rig and deterministic four-influence skinning
# ---------------------------------------------------------------------------
@dataclass
class BoneSpec:
    name: str
    head: tuple[float, float, float]
    tail: tuple[float, float, float]
    parent: str | None
    deform: bool
    radius: float
    family: str
    side: int = 0  # +1 left, -1 right, 0 centre


def bone_spec(name: str, head: Sequence[float], tail: Sequence[float], parent: str | None,
              radius: float, family: str, deform: bool = True, side: int = 0) -> BoneSpec:
    return BoneSpec(name, tuple(float(v) for v in head), tuple(float(v) for v in tail),
                    parent, deform, radius, family, side)


def build_bone_layout(height: float) -> list[BoneSpec]:
    h = height
    bones = [
        bone_spec("root", (0, 0, 0), (0, 0, .12*h), None, .10*h, "control", False),
        bone_spec("pelvis", (0, 0, .43*h), (0, 0, .50*h), "root", .11*h, "torso"),
        bone_spec("spine_01", (0, 0, .50*h), (0, 0, .57*h), "pelvis", .105*h, "torso"),
        bone_spec("spine_02", (0, 0, .57*h), (0, 0, .65*h), "spine_01", .105*h, "torso"),
        bone_spec("chest", (0, 0, .65*h), (0, 0, .70*h), "spine_02", .10*h, "torso"),
        bone_spec("neck_01", (0, 0, .70*h), (0, 0, .745*h), "chest", .055*h, "neck"),
        bone_spec("head", (0, 0, .745*h), (0, 0, .97*h), "neck_01", .19*h, "head"),
    ]
    for suffix, side in (("L", 1), ("R", -1)):
        def p(x: float, y: float, z: float) -> tuple[float, float, float]:
            return (side*x*h, y*h, z*h)

        clavicle = f"clavicle.{suffix}"
        upper = f"upper_arm.{suffix}"
        forearm = f"forearm.{suffix}"
        hand = f"hand.{suffix}"
        thigh = f"thigh.{suffix}"
        shin = f"shin.{suffix}"
        foot = f"foot.{suffix}"
        bones.extend([
            bone_spec(clavicle, p(.025, 0, .675), p(.105, 0, .675), "chest", .055*h, "arm", side=side),
            bone_spec(upper, p(.105, 0, .675), p(.185, 0, .565), clavicle, .042*h, "arm", side=side),
            bone_spec(forearm, p(.185, 0, .565), p(.255, -.005, .455), upper, .034*h, "arm", side=side),
            bone_spec(hand, p(.255, -.005, .455), p(.280, -.005, .415), forearm, .025*h, "hand", side=side),
            bone_spec(thigh, p(.070, 0, .45), p(.095, -.005, .255), "pelvis", .075*h, "leg", side=side),
            bone_spec(shin, p(.095, -.005, .255), p(.095, .005, .055), thigh, .060*h, "leg", side=side),
            bone_spec(foot, p(.095, .005, .055), p(.095, -.070, .025), shin, .035*h, "foot", side=side),
            bone_spec(f"toe.{suffix}", p(.095, -.070, .025), p(.095, -.110, .018), foot, .025*h, "foot", side=side),
        ])

        # A compact five-finger hierarchy. The hand remains easy to retarget;
        # landmark positions are explicitly reported as heuristic, not scanned.
        finger_data = {
            "thumb": ((.258, -.022, .447), (.273, -.034, .430), (.285, -.041, .416), (.293, -.045, .405)),
            "index": ((.276, -.018, .419), (.290, -.021, .399), (.300, -.023, .386), (.306, -.024, .378)),
            "middle": ((.280, -.006, .416), (.296, -.006, .394), (.307, -.006, .379), (.313, -.006, .370)),
            "ring": ((.278, .006, .418), (.293, .009, .398), (.303, .011, .384), (.309, .012, .375)),
            "pinky": ((.270, .018, .425), (.282, .025, .409), (.291, .029, .397), (.297, .031, .389)),
        }
        for finger, points in finger_data.items():
            parent = hand
            for index in range(3):
                name = f"{finger}_{index + 1:02d}.{suffix}"
                bones.append(bone_spec(name, p(*points[index]), p(*points[index + 1]), parent,
                                       .009*h if finger != "thumb" else .011*h, "finger", side=side))
                parent = name

        # IK targets are non-deforming and intentionally excluded from glTF skins.
        bones.extend([
            bone_spec(f"CTRL_hand_ik.{suffix}", p(.255, -.005, .455), p(.295, -.005, .455),
                      "root", .03*h, "control", False, side),
            bone_spec(f"CTRL_elbow_pole.{suffix}", p(.18, -.20, .56), p(.18, -.16, .56),
                      "root", .03*h, "control", False, side),
            bone_spec(f"CTRL_foot_ik.{suffix}", p(.095, .005, .055), p(.095, -.035, .055),
                      "root", .03*h, "control", False, side),
            bone_spec(f"CTRL_knee_pole.{suffix}", p(.095, -.20, .255), p(.095, -.16, .255),
                      "root", .03*h, "control", False, side),
        ])
    return bones


def create_armature(obj: bpy.types.Object, specs: list[BoneSpec], height: float) -> bpy.types.Object:
    collection = ensure_collection("02_RIG")
    data = bpy.data.armatures.new("Chibi_S1_humanoid_armature")
    rig = bpy.data.objects.new("Chibi_S1_RIG", data)
    collection.objects.link(rig)
    rig.show_in_front = True
    data.display_type = "OCTAHEDRAL"
    select_only([rig], active=rig)
    bpy.ops.object.mode_set(mode="EDIT")
    for spec in specs:
        bone = data.edit_bones.new(spec.name)
        bone.head = spec.head
        bone.tail = spec.tail
        bone.use_deform = spec.deform
        bone.align_roll(Vector((0, -1, 0)))
    by_name = {spec.name: spec for spec in specs}
    for spec in specs:
        if spec.parent:
            data.edit_bones[spec.name].parent = data.edit_bones[spec.parent]
    bpy.ops.object.mode_set(mode="OBJECT")

    # Blender 4.x bone collections make the dense hand rig manageable.
    collections = {}
    for family in ("torso", "neck", "head", "arm", "hand", "finger", "leg", "foot", "control"):
        if hasattr(data, "collections"):
            collections[family] = data.collections.new(family.upper())
    for spec in specs:
        bone = data.bones[spec.name]
        if spec.name in collections:
            collections[spec.name].assign(bone)
        elif spec.family in collections:
            collections[spec.family].assign(bone)
        if hasattr(bone, "color") and spec.family == "control":
            bone.color.palette = "THEME04"
        pose = rig.pose.bones[spec.name]
        pose.rotation_mode = "XYZ"
        if hasattr(pose, "ik_stretch"):
            pose.ik_stretch = 0.0

    for suffix in ("L", "R"):
        for target, control, pole, chain in (
            (f"forearm.{suffix}", f"CTRL_hand_ik.{suffix}", f"CTRL_elbow_pole.{suffix}", 2),
            (f"shin.{suffix}", f"CTRL_foot_ik.{suffix}", f"CTRL_knee_pole.{suffix}", 2),
        ):
            constraint = rig.pose.bones[target].constraints.new("IK")
            constraint.name = f"S1_IK_{target}"
            constraint.target = rig
            constraint.subtarget = control
            constraint.chain_count = chain
            constraint.use_stretch = False
            constraint.pole_target = rig
            constraint.pole_subtarget = pole
            constraint.pole_angle = math.radians(90 if suffix == "L" else -90)
            constraint.influence = 1.0

    rig["rig_profile"] = "chibi_humanoid_s1"
    rig["landmarks"] = "Deterministic normalized landmarks; review before production animation"
    rig["height_m"] = height
    obj.parent = rig
    return rig


def segment_distance_squared(points: np.ndarray, head: np.ndarray, tail: np.ndarray) -> np.ndarray:
    segment = tail - head
    denominator = float(np.dot(segment, segment))
    if denominator < 1e-16:
        return np.sum((points - head) ** 2, axis=1)
    t = np.clip(np.sum((points - head) * segment, axis=1) / denominator, 0.0, 1.0)
    closest = head + t[:, None] * segment
    return np.sum((points - closest) ** 2, axis=1)


def smooth_weight_matrix(weights: np.ndarray, mesh: bpy.types.Mesh, iterations: int) -> np.ndarray:
    if iterations <= 0:
        return weights
    log(f"Smoothing {weights.shape[1]} weight channels over mesh adjacency ({iterations} iterations)")
    edges = np.empty(len(mesh.edges) * 2, dtype=np.int32)
    mesh.edges.foreach_get("vertices", edges)
    edges = edges.reshape((-1, 2))
    rows = np.concatenate((edges[:, 0], edges[:, 1]))
    columns = np.concatenate((edges[:, 1], edges[:, 0]))
    degree = np.bincount(rows, minlength=len(weights)).astype(np.float32)
    degree[degree == 0] = 1.0
    for iteration in range(iterations):
        for index in range(weights.shape[1]):
            current = weights[:, index]
            sums = np.bincount(rows, weights=current[columns], minlength=len(weights))
            neighbour_average = sums / degree
            weights[:, index] = current * .65 + neighbour_average * .35
        log(f"Weight smoothing iteration {iteration + 1}/{iterations}")
    return weights


def assign_skin_weights(obj: bpy.types.Object, specs: list[BoneSpec], iterations: int) -> dict:
    deform = [spec for spec in specs if spec.deform]
    points = world_vertices(obj).astype(np.float64)
    count = len(points)
    height = float(points[:, 2].max() - points[:, 2].min())
    bone_count = len(deform)
    weights = np.zeros((count, bone_count), dtype=np.float32)
    log(f"Calculating spatial skin weights for {count:,} vertices and {bone_count} deform bones")
    chunk_size = 16384
    for start in range(0, count, chunk_size):
        end = min(start + chunk_size, count)
        chunk = points[start:end]
        scores = np.zeros((len(chunk), bone_count), dtype=np.float32)
        for index, spec in enumerate(deform):
            distance2 = segment_distance_squared(chunk, np.asarray(spec.head), np.asarray(spec.tail))
            radius2 = max(spec.radius * spec.radius, 1e-12)
            # Compact polynomial falloff never underflows and gives stable nearest
            # candidates even on fingertips and the underside of the feet.
            score = 1.0 / np.power(1.0 + distance2 / radius2, 3.0)
            if spec.side:
                # Smooth cross-midline blending instead of a hard mirror seam.
                signed_x = chunk[:, 0] * spec.side
                gate_width = max(spec.radius * .7, 1e-6)
                gate = np.clip((signed_x + gate_width) / (2 * gate_width), 0.0, 1.0)
                score *= gate
            if spec.family == "finger":
                gate = np.clip((np.abs(chunk[:, 0]) - .18 * height) /
                               max(.04 * height, 1e-6), 0.0, 1.0)
                score *= np.maximum(gate, 1e-8)
            scores[:, index] = score.astype(np.float32)
        best = np.argpartition(scores, -4, axis=1)[:, -4:]
        rows = np.arange(len(chunk))[:, None]
        best_scores = scores[rows, best]
        order = np.argsort(best_scores, axis=1)[:, ::-1]
        best = best[rows, order]
        best_scores = best_scores[rows, order]
        totals = best_scores.sum(axis=1, keepdims=True)
        totals[totals < 1e-20] = 1.0
        weights[start:end] = 0.0
        chunk_rows = np.arange(start, end)
        for slot in range(4):
            weights[chunk_rows, best[:, slot]] = (best_scores[:, slot] / totals[:, 0]).astype(np.float32)
        if start % (chunk_size * 8) == 0:
            log(f"Weight candidates: {end:,}/{count:,}")

    weights = smooth_weight_matrix(weights, obj.data, iterations)
    # Re-prune after adjacency smoothing: glTF and most DCC tools remain within
    # the standard four influences, and every vertex is renormalized.
    best = np.argpartition(weights, -4, axis=1)[:, -4:]
    rows = np.arange(count)[:, None]
    best_values = weights[rows, best]
    order = np.argsort(best_values, axis=1)[:, ::-1]
    best = best[rows, order]
    best_values = best_values[rows, order]
    totals = best_values.sum(axis=1, keepdims=True)
    totals[totals < 1e-20] = 1.0
    best_values = (best_values / totals).astype(np.float32)
    best_values[best_values < 0.00001] = 0.0
    best_values /= np.maximum(best_values.sum(axis=1, keepdims=True), 1e-20)

    obj.vertex_groups.clear()
    groups = [obj.vertex_groups.new(name=spec.name) for spec in deform]
    log("Writing normalized vertex groups to Blender")
    for vertex_index in range(count):
        for slot in range(4):
            weight = float(best_values[vertex_index, slot])
            if weight > 0:
                groups[int(best[vertex_index, slot])].add([vertex_index], weight, "REPLACE")
        if vertex_index and vertex_index % 100000 == 0:
            log(f"Vertex groups: {vertex_index:,}/{count:,}")

    sums = best_values.sum(axis=1)
    return {
        "deform_bones": bone_count,
        "max_influences_per_vertex": int((best_values > 0).sum(axis=1).max()),
        "vertices_with_weights": int((sums > .999).sum()),
        "weight_sum_min": float(sums.min()),
        "weight_sum_max": float(sums.max()),
        "adjacency_smoothing_iterations": iterations,
        "method": "deterministic segment-distance falloff + adjacency smoothing + top-four renormalization",
        "production_status": "baseline_auto_rig_requires_manual_deformation_review",
    }


def write_rig_report(specs: list[BoneSpec], path: Path) -> None:
    payload = {
        "profile": "chibi_humanoid_s1",
        "coordinate_system": "Blender Z-up, character front -Y, +X character left",
        "bone_count": len(specs),
        "deform_bone_count": sum(spec.deform for spec in specs),
        "controls": [spec.name for spec in specs if not spec.deform],
        "ik": {
            "arms": "forearm.L/R, two-bone chain, hand target + elbow pole",
            "legs": "shin.L/R, two-bone chain, foot target + knee pole",
        },
        "limitations": [
            "Landmarks are normalized heuristic positions, not motion-capture or scanned joints.",
            "Finger placement and shoulder/hip weights require visual review in the intended poses.",
            "No claim of production-ready cinematic deformation is made by the automatic pipeline.",
        ],
        "bones": [asdict(spec) for spec in specs],
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Studio, export and validation
# ---------------------------------------------------------------------------
def aim_at(obj: bpy.types.Object, target: Sequence[float]) -> None:
    direction = Vector(target) - obj.location
    obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def add_area_light(collection: bpy.types.Collection, name: str, position: Sequence[float],
                   target: Sequence[float], energy: float, size: float, color: Sequence[float]) -> None:
    data = bpy.data.lights.new(name, "AREA")
    data.energy = energy
    data.shape = "DISK"
    data.size = size
    data.color = color
    obj = bpy.data.objects.new(name, data)
    collection.objects.link(obj)
    obj.location = position
    aim_at(obj, target)


def setup_studio(height: float, args: argparse.Namespace) -> tuple[bpy.types.Collection, dict[str, bpy.types.Object]]:
    scene = bpy.context.scene
    studio = ensure_collection("90_STUDIO_not_exported")
    ground_mesh = bpy.data.meshes.new("S1_studio_ground_mesh")
    ground_mesh.from_pydata([(-2*height, -2*height, -.001), (2*height, -2*height, -.001),
                             (2*height, 2*height, -.001), (-2*height, 2*height, -.001)], [], [(0, 1, 2, 3)])
    ground = bpy.data.objects.new("S1_studio_ground", ground_mesh)
    studio.objects.link(ground)
    material = bpy.data.materials.new("S1_studio_matte")
    material.diffuse_color = (.055, .065, .06, 1)
    material.use_nodes = True
    shader = material.node_tree.nodes.get("Principled BSDF")
    shader.inputs["Base Color"].default_value = (.055, .065, .06, 1)
    shader.inputs["Roughness"].default_value = .82
    ground.data.materials.append(material)

    h = height
    target = (0, 0, .51*h)
    add_area_light(studio, "S1_KEY", (-1.35*h, -1.6*h, 1.75*h), target, 120*h*h, 1.15*h, (1.0, .88, .78))
    add_area_light(studio, "S1_FILL", (1.5*h, -.8*h, 1.05*h), target, 65*h*h, 1.0*h, (.76, .86, 1.0))
    add_area_light(studio, "S1_RIM", (.4*h, 1.3*h, 1.6*h), target, 160*h*h, .85*h, (.92, 1.0, .88))
    world = bpy.data.worlds.new("S1_neutral_world") if not bpy.data.worlds else bpy.data.worlds[0]
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (.12, .14, .13, 1)
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = .18
    scene.world = world

    cameras = {}
    positions = {
        "front": (0, -2.5*h, .53*h),
        "threequarter": (1.45*h, -2.15*h, .83*h),
        "back": (0, 2.5*h, .53*h),
    }
    for name, position in positions.items():
        data = bpy.data.cameras.new(f"S1_camera_{name}")
        data.type = "ORTHO"
        data.ortho_scale = 1.16*h
        data.lens = 70
        camera = bpy.data.objects.new(f"S1_camera_{name}", data)
        studio.objects.link(camera)
        camera.location = position
        aim_at(camera, target)
        cameras[name] = camera

    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = args.preview_samples
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 8
    scene.cycles.transmission_bounces = 6
    scene.render.resolution_x = args.preview_width
    scene.render.resolution_y = round(args.preview_width * 1.25)
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "16"
    scene.render.film_transparent = False
    scene.view_settings.view_transform = "AgX"
    if hasattr(scene.view_settings, "look"):
        try:
            scene.view_settings.look = "AgX - Medium High Contrast"
        except TypeError:
            pass
    scene.view_settings.exposure = -0.4
    return studio, cameras


def render_previews(cameras: dict[str, bpy.types.Object], directory: Path,
                    obj: bpy.types.Object, preview_subdivision: int) -> list[str]:
    directory.mkdir(parents=True, exist_ok=True)
    results = []
    scene = bpy.context.scene
    subdivision = next(modifier for modifier in obj.modifiers if modifier.type == "SUBSURF")
    saved_levels = subdivision.levels
    saved_render_levels = subdivision.render_levels
    subdivision.levels = preview_subdivision
    subdivision.render_levels = preview_subdivision
    try:
        for name, camera in cameras.items():
            scene.camera = camera
            path = directory / f"{ASSET_NAME}_{name}.png"
            scene.render.filepath = str(path)
            log(f"Rendering {name} preview at subdivision {preview_subdivision}")
            bpy.ops.render.render(write_still=True)
            results.append(str(path))
    finally:
        subdivision.levels = saved_levels
        subdivision.render_levels = saved_render_levels
    return results


def export_blend(path: Path) -> None:
    for image in bpy.data.images:
        if image.source == "FILE" and image.size[0]:
            try:
                image.pack()
            except RuntimeError:
                pass
    bpy.ops.wm.save_as_mainfile(filepath=str(path), compress=True)


def export_glb(obj: bpy.types.Object, rig: bpy.types.Object, path: Path, subdivision_level: int,
               defer_images: bool = True) -> None:
    select_only([obj, rig], active=obj)
    options = {
        "filepath": str(path),
        "export_format": "GLB",
        "use_selection": True,
        "export_apply": True,
        "export_yup": True,
        "export_texcoords": True,
        "export_normals": True,
        "export_tangents": True,
        "export_materials": "EXPORT",
        # Three decoded 8K images can otherwise add several GiB to the export
        # peak. Original PNGs are embedded losslessly by stream_glb_pbr below.
        "export_image_format": "NONE" if defer_images else "AUTO",
        "export_jpeg_quality": 100,
        "export_skins": True,
        "export_all_influences": False,
        "export_def_bones": True,
        "export_rest_position_armature": True,
        "export_animations": False,
        "export_cameras": False,
        "export_lights": False,
        "export_extras": True,
    }
    log(f"Exporting rigged GLB with subdivision level {subdivision_level}")
    bpy.ops.export_scene.gltf(**supported_options(bpy.ops.export_scene.gltf, options))


def stream_glb_pbr(path: Path, texture_dir: Path, texture_size: int) -> dict:
    """Embed original PNG bytes without Blender's 8K image encoding peak.

    Geometry/skin/tangents come from Blender. This function only appends binary
    bufferViews and patches the small JSON chunk. PNG payloads are streamed in
    8 MiB blocks and are never resized, decoded or recompressed.
    """
    paths = {
        role: texture_dir / f"{ASSET_NAME}_{role}_{texture_tag(texture_size)}.png"
        for role in ("basecolor", "normal", "orm")
    }
    paths = {role: image for role, image in paths.items() if image.is_file()}
    if not paths:
        return {"repacked": False, "byte_preserving": True, "images": {}}

    with path.open("rb") as source:
        header = source.read(20)
        if len(header) != 20 or header[:4] != b"glTF":
            raise RuntimeError("Cannot repack invalid GLB")
        json_length = struct.unpack_from("<I", header, 12)[0]
        document = json.loads(source.read(json_length).decode("utf-8"))
        bin_length, bin_type = struct.unpack("<II", source.read(8))
        if bin_type != 0x004E4942:
            raise RuntimeError("Cannot repack GLB without BIN chunk")
        binary_offset = source.tell()

    # Khronos NODE_SKINNED_MESH_NON_ROOT: Blender expects Armature as the mesh
    # parent during export, while glTF requires the skinned mesh at scene root.
    # Rig and object transforms are identity after normalization, so detaching
    # only the JSON hierarchy preserves the evaluated world-space result.
    nodes = document.get("nodes", [])
    skinned = {index for index, node in enumerate(nodes) if "mesh" in node and "skin" in node}
    for node in nodes:
        if "children" in node:
            node["children"] = [child for child in node["children"] if child not in skinned]
            if not node["children"]:
                node.pop("children")
    for scene in document.get("scenes", []):
        roots = scene.setdefault("nodes", [])
        roots[:] = [root for root in roots if root not in skinned]
        roots.extend(index for index in sorted(skinned) if index not in roots)

    document["images"] = []
    document["textures"] = []
    document.setdefault("samplers", [])
    if not document["samplers"]:
        document["samplers"].append({"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497})
    document.setdefault("bufferViews", [])
    document.setdefault("buffers", [{"byteLength": bin_length}])
    if not document["buffers"]:
        document["buffers"] = [{"byteLength": bin_length}]
    document.setdefault("materials", [])
    if not document["materials"]:
        document["materials"].append({"name": "Chibi_S1_satin_skin", "doubleSided": True, "pbrMetallicRoughness": {}})
    material = document["materials"][0]
    material["name"] = "Chibi_S1_satin_skin"
    material["doubleSided"] = True
    pbr = material.setdefault("pbrMetallicRoughness", {})
    pbr["metallicFactor"] = 0.0
    pbr["roughnessFactor"] = 1.0
    pbr.pop("baseColorTexture", None)
    pbr.pop("metallicRoughnessTexture", None)
    material.pop("normalTexture", None)
    material.pop("occlusionTexture", None)
    for mesh in document.get("meshes", []):
        for primitive in mesh.get("primitives", []):
            primitive["material"] = 0

    texture_indices = {}
    image_records = {}
    new_bin_length = bin_length
    for role, image_path in paths.items():
        padding = (-new_bin_length) % 4
        new_bin_length += padding
        byte_offset = new_bin_length
        byte_length = image_path.stat().st_size
        view_index = len(document["bufferViews"])
        document["bufferViews"].append({"buffer": 0, "byteOffset": byte_offset, "byteLength": byte_length})
        image_index = len(document["images"])
        document["images"].append({
            "name": f"{ASSET_NAME}_{role}_{texture_tag(texture_size)}",
            "mimeType": "image/png",
            "bufferView": view_index,
        })
        texture_index = len(document["textures"])
        document["textures"].append({"sampler": 0, "source": image_index})
        texture_indices[role] = texture_index
        image_records[role] = {
            "bufferView": view_index,
            "byteOffset": byte_offset,
            "byteLength": byte_length,
            "sha256": sha256(image_path),
        }
        new_bin_length += byte_length
    new_bin_length += (-new_bin_length) % 4

    if "basecolor" in texture_indices:
        pbr["baseColorTexture"] = {"index": texture_indices["basecolor"]}
    if "orm" in texture_indices:
        pbr["metallicRoughnessTexture"] = {"index": texture_indices["orm"]}
        material["occlusionTexture"] = {"index": texture_indices["orm"]}
    if "normal" in texture_indices:
        material["normalTexture"] = {"index": texture_indices["normal"], "scale": .46}
    document["buffers"][0]["byteLength"] = new_bin_length
    document.setdefault("asset", {}).setdefault("extras", {})["chibiS1TextureRepack"] = "original PNG bytes, streamed losslessly"

    json_bytes = json.dumps(document, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    json_bytes += b" " * ((-len(json_bytes)) % 4)
    total_length = 20 + len(json_bytes) + 8 + new_bin_length
    temporary = path.with_suffix(".repack.glb")
    with path.open("rb") as source, temporary.open("wb") as output:
        output.write(b"glTF" + struct.pack("<II", 2, total_length))
        output.write(struct.pack("<II", len(json_bytes), 0x4E4F534A))
        output.write(json_bytes)
        output.write(struct.pack("<II", new_bin_length, 0x004E4942))
        source.seek(binary_offset)
        remaining = bin_length
        while remaining:
            block = source.read(min(8 * 1024 * 1024, remaining))
            if not block:
                raise RuntimeError("Unexpected end of geometry BIN chunk")
            output.write(block)
            remaining -= len(block)
        current = bin_length
        for role, image_path in paths.items():
            output.write(b"\0" * ((-current) % 4))
            current += (-current) % 4
            expected_offset = image_records[role]["byteOffset"]
            if current != expected_offset:
                raise RuntimeError("Internal GLB bufferView offset mismatch")
            with image_path.open("rb") as image:
                shutil.copyfileobj(image, output, length=8 * 1024 * 1024)
            current += image_path.stat().st_size
        output.write(b"\0" * ((-current) % 4))
    if temporary.stat().st_size != total_length:
        temporary.unlink(missing_ok=True)
        raise RuntimeError("Repacked GLB length mismatch")
    temporary.replace(path)
    log(f"Streamed {len(paths)} original PNG maps into GLB without recompression")
    return {"repacked": True, "byte_preserving": True, "images": image_records}


def inspect_glb(path: Path, requested_texture_size: int) -> dict:
    data = path.read_bytes()
    if len(data) < 28 or data[:4] != b"glTF":
        raise RuntimeError("Output GLB has an invalid header")
    version, total_length = struct.unpack_from("<II", data, 4)
    json_length, json_type = struct.unpack_from("<II", data, 12)
    if version != 2 or total_length != len(data) or json_type != 0x4E4F534A:
        raise RuntimeError("Output GLB chunk/header validation failed")
    document = json.loads(data[20:20 + json_length].decode("utf-8"))
    bin_header = 20 + json_length
    bin_length, bin_type = struct.unpack_from("<II", data, bin_header)
    if bin_type != 0x004E4942:
        raise RuntimeError("Output GLB has no BIN chunk")
    binary = data[bin_header + 8:bin_header + 8 + bin_length]
    images = []
    for image in document.get("images", []):
        record = {"name": image.get("name"), "mimeType": image.get("mimeType")}
        if "bufferView" in image:
            view = document["bufferViews"][image["bufferView"]]
            offset = view.get("byteOffset", 0)
            payload = binary[offset:offset + view["byteLength"]]
            if payload[:8] == b"\x89PNG\r\n\x1a\n":
                record["width"], record["height"] = struct.unpack_from(">II", payload, 16)
        images.append(record)
    skins = document.get("skins", [])
    primitives = [primitive for mesh in document.get("meshes", []) for primitive in mesh.get("primitives", [])]
    triangles = 0
    for primitive in primitives:
        if "indices" in primitive:
            triangles += document["accessors"][primitive["indices"]]["count"] // 3
    texture_sizes_ok = bool(images) and all(
        image.get("width") == requested_texture_size and image.get("height") == requested_texture_size
        for image in images if image.get("mimeType") == "image/png"
    )
    joints = max((len(skin.get("joints", [])) for skin in skins), default=0)
    return {
        "magic": "glTF",
        "container_version": version,
        "byte_length": len(data),
        "mesh_count": len(document.get("meshes", [])),
        "primitive_count": len(primitives),
        "triangles": triangles,
        "skin_count": len(skins),
        "max_joint_count": joints,
        "images": images,
        "all_embedded_pngs_requested_resolution": texture_sizes_ok,
        "has_tangent_attributes": any("TANGENT" in primitive.get("attributes", {}) for primitive in primitives),
        "embedded_images": all("bufferView" in image for image in document.get("images", [])),
    }


def zip_directory(directory: Path, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_STORED) as archive:
        for path in sorted(directory.rglob("*")):
            if path.is_file():
                archive.write(path, arcname=str(path.relative_to(directory)))


def write_manifest(out_dir: Path) -> Path:
    manifest = out_dir / "SHA256SUMS.txt"
    lines = []
    for path in sorted(out_dir.rglob("*")):
        relative = path.relative_to(out_dir)
        if (path.is_file() and path != manifest and "packages" not in relative.parts
                and not any(part.startswith(".") for part in relative.parts)):
            lines.append(f"{sha256(path)}  {relative}")
    manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return manifest


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def main() -> None:
    args = parse_args()
    bpy.context.preferences.filepaths.save_version = 0
    args.out_dir = Path(args.out_dir).resolve()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = args.out_dir / ".work"
    work_dir.mkdir(exist_ok=True)
    source_input = args.input
    if source_input.startswith(("https://", "http://")):
        suffix = Path(source_input.split("?", 1)[0]).suffix or ".glb"
        source = work_dir / f"Chibi_source{suffix}"
        download(source_input, source)
    else:
        source = Path(source_input).resolve()
    if not source.is_file():
        raise FileNotFoundError(source)

    embedded_sources = extract_embedded_glb_pngs(source, work_dir / "embedded_png", args.texture_size)
    obj = import_source(source)
    normalization = normalize_mesh(obj, args.target_height)
    archive = archive_source(obj)
    recalculate_and_smooth(obj, args)
    move_to_collection(obj, ensure_collection("01_MODEL"))
    base_counts = mesh_counts(obj)
    texture_dir = args.out_dir / "textures"
    texture_report = collect_and_export_textures(args, texture_dir, embedded_sources)
    material, material_settings = build_skin_material(obj, texture_dir, args.target_height, args.texture_size)

    specs = build_bone_layout(args.target_height)
    rig = create_armature(obj, specs, args.target_height)
    weight_report = assign_skin_weights(obj, specs, args.weight_smoothing)
    armature_modifier = obj.modifiers.new("S1_humanoid_deformation", "ARMATURE")
    armature_modifier.object = rig
    armature_modifier.use_deform_preserve_volume = True
    # Deformation must run before render subdivision; surface relaxation stays first.
    select_only([obj], active=obj)
    bpy.ops.object.modifier_move_up(modifier=armature_modifier.name)
    obj["asset_version"] = args.version
    obj["source_sha256"] = sha256(source)
    obj["mannequin_pipeline"] = "non_sexualized_technical_remaster"
    rig["asset_version"] = args.version
    rig_report_path = args.out_dir / f"{ASSET_NAME}_rig.json"
    write_rig_report(specs, rig_report_path)

    _studio, cameras = setup_studio(args.target_height, args)
    blend_path = args.out_dir / f"{ASSET_NAME}.blend"
    export_blend(blend_path)

    # Reopen the checkpoint to release temporary BMesh/NumPy allocations before
    # the memory-heavy glTF export. The archive is temporarily removed only in
    # this export session; reopening the checkpoint afterwards restores it.
    log("Reloading release checkpoint to lower export memory pressure")
    bpy.ops.wm.open_mainfile(filepath=str(blend_path))
    bpy.context.preferences.filepaths.save_version = 0
    obj = bpy.data.objects[ASSET_NAME]
    rig = bpy.data.objects["Chibi_S1_RIG"]
    material = bpy.data.materials["Chibi_S1_satin_skin"]
    cameras = {name: bpy.data.objects[f"S1_camera_{name}"] for name in ("front", "threequarter", "back")}
    archived = bpy.data.objects.get("SOURCE_unmodified_normalized_geometry")
    if archived is not None:
        archived_mesh = archived.data
        bpy.data.objects.remove(archived, do_unlink=True)
        if archived_mesh.users == 0:
            bpy.data.meshes.remove(archived_mesh)
    gc.collect()

    glb_path = args.out_dir / f"{ASSET_NAME}.glb"
    gltf_shader_links(material, export_mode=True)
    export_glb(obj, rig, glb_path, args.subdivision_export, defer_images=bool(texture_report["maps"]))
    repack_report = stream_glb_pbr(glb_path, texture_dir, args.texture_size)

    # Restore the full-quality shader, source archive and studio from the clean
    # checkpoint rather than risking a second save of export-only direct links.
    bpy.ops.wm.open_mainfile(filepath=str(blend_path))
    bpy.context.preferences.filepaths.save_version = 0
    obj = bpy.data.objects[ASSET_NAME]
    rig = bpy.data.objects["Chibi_S1_RIG"]
    cameras = {name: bpy.data.objects[f"S1_camera_{name}"] for name in ("front", "threequarter", "back")}
    preview_paths = []
    if not args.skip_previews:
        preview_paths = render_previews(cameras, args.out_dir / "previews", obj, args.preview_subdivision)
    bpy.context.scene.camera = cameras["threequarter"]
    select_only([obj, rig], active=obj)
    export_blend(blend_path)

    packages = args.out_dir / "packages"
    texture_zip = packages / f"{ASSET_NAME}_{texture_tag(args.texture_size)}_textures.zip"
    zip_directory(texture_dir, texture_zip)
    preview_zip = None
    if preview_paths:
        preview_zip = packages / f"{ASSET_NAME}_previews.zip"
        zip_directory(args.out_dir / "previews", preview_zip)

    glb_report = inspect_glb(glb_path, args.texture_size)
    checks = {
        "blend_exists_and_nonempty": blend_path.stat().st_size > 1024,
        "glb_exists_and_valid_container": glb_report["byte_length"] == glb_path.stat().st_size,
        "rigged_skin_exported": glb_report["skin_count"] >= 1 and glb_report["max_joint_count"] >= 50,
        "weights_normalized": weight_report["weight_sum_min"] > .999 and weight_report["weight_sum_max"] < 1.001,
        "four_or_fewer_influences": weight_report["max_influences_per_vertex"] <= 4,
        "all_vertices_weighted": weight_report["vertices_with_weights"] == base_counts["vertices"],
        "tangents_exported": glb_report["has_tangent_attributes"],
        "textures_embedded": glb_report["embedded_images"],
        "source_png_bytes_preserved": texture_report["all_byte_identical_to_embedded_source"] if embedded_sources else True,
        "requested_texture_resolution_preserved": (
            texture_report["all_requested_resolution"] and glb_report["all_embedded_pngs_requested_resolution"]
        ) if texture_report["maps"] else bool(args.allow_untextured),
    }
    validation = {"passed": all(checks.values()), "checks": checks, "glb": glb_report}
    report = {
        "pipeline": "Chibi Pretty standalone technical mannequin remaster",
        "version": args.version,
        "blender_version": bpy.app.version_string,
        "source": {
            "input": source_input,
            "sha256": sha256(source),
            "bytes": source.stat().st_size,
        },
        "normalization": normalization,
        "base_mesh": base_counts,
        "subdivision": {"export": args.subdivision_export, "render": args.subdivision_render, "preview": args.preview_subdivision},
        "textures": texture_report,
        "glb_texture_stream": repack_report,
        "material": material_settings,
        "rig": weight_report,
        "outputs": {
            "blend": blend_path.name,
            "glb": glb_path.name,
            "rig_report": rig_report_path.name,
            "texture_package": str(texture_zip.relative_to(args.out_dir)),
            "preview_package": str(preview_zip.relative_to(args.out_dir)) if preview_zip else None,
            "previews": [str(Path(path).relative_to(args.out_dir)) for path in preview_paths],
        },
        "format_notes": [
            "Blend contains the full procedural SSS/micro-bump shader and studio.",
            "GLB contains portable PBR maps, normals, tangents and skin; original PNG bytes are embedded by a streaming repack to avoid an 8K encoding memory spike.",
            "Blender-only SSS/micro-bump are not claimed as portable glTF features.",
            "The archived source collection is excluded from rendering and GLB export.",
        ],
        "limitations": [
            "No intimate anatomical additions or refinements are performed.",
            "No manual sculpt, new painted 8K texture, scan-based skin, clothing, hair or eye asset is claimed.",
            "Automatic rig weights require manual pose testing before production animation.",
        ],
        "validation": validation,
    }
    report_path = args.out_dir / f"{ASSET_NAME}_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    write_manifest(args.out_dir)
    # Work files are temporary inputs, not release assets.
    shutil.rmtree(work_dir, ignore_errors=True)
    log(f"Report: {report_path}")
    log(f"Validation: {'PASS' if validation['passed'] else 'FAIL'}")
    if not validation["passed"]:
        failed = [name for name, passed in checks.items() if not passed]
        raise RuntimeError("Release validation failed: " + ", ".join(failed))
    log(f"Done: {blend_path} and {glb_path}")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        raise
