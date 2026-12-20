"""Kragg, an original four-armed stone brawler, built from primitives in Blender (run with the bpy module).

Usage: python build_kragg.py OUTPUT_DIR
Writes kragg.blend, kragg.glb, kragg.fbx and preview renders (front, three-quarter, side).
"""
import math
import os
import sys

import bpy
from mathutils import Vector

OUT = os.path.abspath(sys.argv[-1] if len(sys.argv) > 1 else '.')
os.makedirs(OUT, exist_ok=True)

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene


# ------------------------------------------------------------------ materials
def mat(name, rgb, rough=0.6, metal=0.0, emit=None, emit_strength=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes['Principled BSDF']
    b.inputs['Base Color'].default_value = (*rgb, 1)
    b.inputs['Roughness'].default_value = rough
    b.inputs['Metallic'].default_value = metal
    if emit:
        b.inputs['Emission Color'].default_value = (*emit, 1)
        b.inputs['Emission Strength'].default_value = emit_strength
    return m


def srgb(h):
    h = h.lstrip('#')
    c = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    return tuple(((v + 0.055) / 1.055) ** 2.4 if v > 0.04045 else v / 12.92 for v in c)


M = {
    'skin': mat('Skin_Slate', srgb('#4f7f80'), 0.75),
    'stone': mat('Stone_Plates', srgb('#33525a'), 0.9),
    'armor': mat('Armor_Rust', srgb('#b5552a'), 0.45, 0.35),
    'leather': mat('Leather', srgb('#5a3a22'), 0.7),
    'cloth': mat('Trousers', srgb('#6b5a46'), 0.85),
    'gold': mat('Gold', srgb('#d9a441'), 0.3, 1.0),
    'bone': mat('Bone', srgb('#e8dcc0'), 0.5),
    'eye': mat('Eyes_Amber', srgb('#ffb238'), 0.2, 0, srgb('#ffb238'), 6.0),
    'dark': mat('Mouth_Dark', srgb('#1d2428'), 0.8),
}

parts = {k: [] for k in M}


def finish(obj, key, subdiv=2, smooth=True):
    obj.data.materials.append(M[key])
    if smooth:
        for p in obj.data.polygons:
            p.use_smooth = True
    if subdiv:
        mod = obj.modifiers.new('sub', 'SUBSURF')
        mod.levels = subdiv
        mod.render_levels = subdiv
    parts[key].append(obj)
    return obj


def blob(loc, scale, key, rot=(0, 0, 0), subdiv=2):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=12, location=loc)
    o = bpy.context.object
    o.scale = scale
    o.rotation_euler = rot
    return finish(o, key, subdiv)


def limb(p1, p2, r1, r2, key, joints=True, verts=40):
    """A tapered tube from p1 to p2, with ball joints at both ends."""
    a, b = Vector(p1), Vector(p2)
    d = b - a
    bpy.ops.mesh.primitive_cone_add(vertices=verts, radius1=r1, radius2=r2, depth=d.length,
                                    location=(a + b) / 2)
    o = bpy.context.object
    o.rotation_mode = 'QUATERNION'
    o.rotation_quaternion = Vector((0, 0, 1)).rotation_difference(d.normalized())
    finish(o, key, subdiv=0)
    if joints:
        blob(a, (r1, r1, r1), key, subdiv=1)
        blob(b, (r2, r2, r2), key, subdiv=1)
    return o


def cone(base, tip, r, key, verts=12):
    a, b = Vector(base), Vector(tip)
    d = b - a
    bpy.ops.mesh.primitive_cone_add(vertices=verts, radius1=r, radius2=0.0, depth=d.length, location=(a + b) / 2)
    o = bpy.context.object
    o.rotation_mode = 'QUATERNION'
    o.rotation_quaternion = Vector((0, 0, 1)).rotation_difference(d.normalized())
    return finish(o, key, subdiv=1)


def ring(loc, major, minor, key, scale=(1, 1, 1), rot=(0, 0, 0)):
    bpy.ops.mesh.primitive_torus_add(major_radius=major, minor_radius=minor, major_segments=32, minor_segments=10,
                                     location=loc, rotation=rot)
    o = bpy.context.object
    o.scale = scale
    return finish(o, key, subdiv=1)


def horn(side):
    """A horn that sweeps out, up and back, built from tapering segments."""
    pts = []
    for i in range(7):
        t = i / 6
        x = side * (0.19 + 0.20 * t)
        z = 2.24 + 0.05 * t + 0.20 * t * t
        y = 0.02 + 0.10 * t
        pts.append(Vector((x, y, z)))
    for i in range(6):
        r1 = 0.065 * (1 - i / 6) + 0.006
        r2 = 0.065 * (1 - (i + 1) / 6) + 0.003
        limb(pts[i], pts[i + 1], r1, r2, 'bone', joints=(i < 5), verts=14)


# ------------------------------------------------------------------ body
# legs (thick, slightly bowed), trousers down to the ankle wraps
for s in (-1, 1):
    hip, knee, ankle = (s * 0.21, 0.0, 1.02), (s * 0.27, -0.04, 0.56), (s * 0.26, 0.0, 0.16)
    limb(hip, knee, 0.20, 0.16, 'cloth')
    limb(knee, ankle, 0.155, 0.115, 'cloth')
    ring((s * 0.26, 0.0, 0.2), 0.12, 0.035, 'leather')          # ankle wrap
    ring((s * 0.27, -0.04, 0.58), 0.165, 0.03, 'leather')       # knee strap
    # stone feet: a heel and three toes with bone claws
    blob((s * 0.26, -0.02, 0.09), (0.13, 0.15, 0.09), 'skin')
    for k, dx in enumerate((-0.07, 0.0, 0.07)):
        tip = (s * 0.26 + dx, -0.30, 0.05)
        limb((s * 0.26 + dx * 0.6, -0.1, 0.07), tip, 0.05, 0.04, 'skin', verts=12)
        cone(tip, (s * 0.26 + dx, -0.37, 0.03), 0.035, 'bone')

# hips and belt
blob((0, 0, 1.08), (0.40, 0.27, 0.20), 'cloth')
ring((0, 0, 1.2), 0.40, 0.05, 'leather', scale=(1, 0.70, 1))
bpy.ops.mesh.primitive_cube_add(size=0.12, location=(0, -0.29, 1.2))
finish(bpy.context.object, 'gold', subdiv=0, smooth=False).scale = (1.1, 0.35, 0.9)

# torso: a barrel chest in a rust armoured harness, skin showing at the waist and sides
blob((0, 0, 1.36), (0.36, 0.25, 0.2), 'skin')                  # waist
blob((0, 0.0, 1.62), (0.58, 0.38, 0.36), 'skin')                # chest
blob((0, -0.06, 1.63), (0.50, 0.35, 0.30), 'armor')             # breastplate, proud of the chest at the front
for s in (-1, 1):                                               # cross straps over the shoulders
    limb((s * 0.40, -0.22, 1.90), (-s * 0.16, -0.40, 1.42), 0.04, 0.04, 'leather', joints=False)
bpy.ops.mesh.primitive_cylinder_add(vertices=32, radius=0.11, depth=0.04, location=(0, -0.40, 1.63),
                                    rotation=(math.pi / 2, 0, 0))
finish(bpy.context.object, 'gold', subdiv=0)                    # medallion
bpy.ops.mesh.primitive_cylinder_add(vertices=6, radius=0.05, depth=0.03, location=(0, -0.425, 1.63),
                                    rotation=(math.pi / 2, 0, 0))
finish(bpy.context.object, 'armor', subdiv=0)                   # its hexagonal stone

# neck and head
limb((0, 0.02, 1.9), (0, -0.02, 2.04), 0.16, 0.14, 'skin')
blob((0, -0.03, 2.14), (0.21, 0.21, 0.22), 'skin')              # skull
blob((0, -0.12, 2.03), (0.20, 0.15, 0.10), 'skin')              # heavy jaw
blob((0, -0.18, 2.215), (0.17, 0.06, 0.035), 'stone')           # brow ridge
blob((0, -0.24, 2.12), (0.045, 0.05, 0.05), 'skin')             # nose
blob((0, -0.255, 2.045), (0.09, 0.02, 0.012), 'dark')           # mouth line
for s in (-1, 1):
    blob((s * 0.075, -0.205, 2.17), (0.035, 0.02, 0.022), 'eye')
    cone((s * 0.085, -0.22, 2.03), (s * 0.10, -0.26, 2.12), 0.026, 'bone')   # lower tusks
    horn(s)
# stone crest down the back of the head
for i, z in enumerate((2.33, 2.25, 2.15)):
    cone((0, 0.12 + i * 0.03, z - 0.04), (0, 0.24 + i * 0.03, z + 0.02), 0.05, 'stone')


# ------------------------------------------------------------------ four arms
def arm(side, shoulder, elbow, wrist, r_up, r_low, fist_r):
    limb(shoulder, elbow, r_up, r_up * 0.8, 'skin')
    limb(elbow, wrist, r_up * 0.8, r_low, 'skin')
    # leather bracer around the middle of the forearm
    e, w = Vector(elbow), Vector(wrist)
    limb(e.lerp(w, 0.35), e.lerp(w, 0.85), r_up * 0.85, r_low * 1.12, 'leather', joints=False)
    # fist with three knuckles
    d = (w - e).normalized()
    c = w + d * fist_r * 0.9
    blob(c, (fist_r, fist_r * 0.9, fist_r * 1.1), 'skin')
    across = d.cross(Vector((1, 0, 0))).normalized()  # runs front to back across the fist
    for k in (-1, 0, 1):
        blob(c + d * fist_r * 0.55 + Vector((0, -fist_r * 0.55, 0)) + across * k * fist_r * 0.5,
             (fist_r * 0.32,) * 3, 'stone', subdiv=1)


for s in (-1, 1):
    # upper pair: massive, hanging slightly forward
    blob((s * 0.60, 0.02, 1.80), (0.24, 0.22, 0.20), 'skin')
    arm(s, (s * 0.66, 0.02, 1.76), (s * 0.86, -0.06, 1.30), (s * 0.92, -0.14, 0.90), 0.17, 0.12, 0.13)
    # lower pair: a little smaller, from under the ribs
    blob((s * 0.50, 0.04, 1.44), (0.17, 0.16, 0.15), 'skin')
    arm(s, (s * 0.54, 0.04, 1.42), (s * 0.70, -0.14, 1.06), (s * 0.66, -0.22, 0.72), 0.13, 0.095, 0.105)
    # rocky plates on the upper shoulders
    for k, (dx, dz, sc) in enumerate(((0.0, 0.14, 0.15), (0.12, 0.06, 0.12), (-0.08, 0.10, 0.10))):
        blob((s * (0.62 + dx), 0.04, 1.80 + dz), (sc, sc * 0.8, sc * 0.55), 'stone',
             rot=(0.3 * k, s * 0.4, 0.2 * k), subdiv=1)
    # pauldron over the upper shoulder
    blob((s * 0.56, -0.02, 1.90), (0.2, 0.2, 0.09), 'armor', rot=(0, s * -0.5, 0))


# ------------------------------------------------------------------ merge by material, name, export
bpy.ops.object.select_all(action='DESELECT')
merged = []
for key, objs in parts.items():
    if not objs:
        continue
    for o in objs:
        o.select_set(True)
        bpy.context.view_layer.objects.active = o
        bpy.ops.object.convert(target='MESH')  # apply the modifiers
    bpy.ops.object.join()
    j = bpy.context.object
    j.name = f'Kragg_{M[key].name}'
    bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
    merged.append(j)
    bpy.ops.object.select_all(action='DESELECT')

# one empty to hold the parts together
bpy.ops.object.empty_add(location=(0, 0, 0))
root = bpy.context.object
root.name = 'Kragg'
for o in merged:
    o.parent = root

tris = sum(len(o.data.polygons) for o in merged)
print('faces', tris)

bpy.ops.wm.save_as_mainfile(filepath=os.path.join(OUT, 'kragg.blend'))
bpy.ops.export_scene.gltf(filepath=os.path.join(OUT, 'kragg.glb'), export_format='GLB')
bpy.ops.export_scene.fbx(filepath=os.path.join(OUT, 'kragg.fbx'), apply_scale_options='FBX_SCALE_ALL')

# ------------------------------------------------------------------ preview renders
world = bpy.data.worlds.new('w')
scene.world = world
world.use_nodes = True
world.node_tree.nodes['Background'].inputs['Color'].default_value = (0.82, 0.82, 0.84, 1)
world.node_tree.nodes['Background'].inputs['Strength'].default_value = 0.35

bpy.ops.mesh.primitive_plane_add(size=12, location=(0, 0, 0))
floor = bpy.context.object
fm = mat('Floor', (0.7, 0.7, 0.72), 0.9)
floor.data.materials.append(fm)

def light(name, loc, energy, size):
    ld = bpy.data.lights.new(name, 'AREA')
    ld.energy = energy
    ld.size = size
    lo = bpy.data.objects.new(name, ld)
    lo.location = loc
    lo.rotation_euler = (Vector((0, 0, 1.3)) - Vector(loc)).to_track_quat('-Z', 'Y').to_euler()
    scene.collection.objects.link(lo)

light('key', (-3, -4, 4), 380, 3)
light('fill', (4, -3, 2.5), 120, 3)
light('rim', (0, 4, 3.5), 300, 2)

cam_data = bpy.data.cameras.new('cam')
cam_data.lens = 55
cam = bpy.data.objects.new('cam', cam_data)
scene.collection.objects.link(cam)
scene.camera = cam

scene.render.engine = 'CYCLES'
scene.cycles.device = 'CPU'
scene.cycles.samples = 48
scene.cycles.use_denoising = True
scene.render.resolution_x = 900
scene.render.resolution_y = 1200
scene.view_settings.view_transform = 'Standard'

target = Vector((0, 0, 1.2))
for name, ang in (('front', 0), ('three_quarter', -35), ('side', -90)):
    a = math.radians(ang)
    dist = 6.4
    cam.location = Vector((math.sin(a) * dist, -math.cos(a) * dist, 1.55))
    cam.rotation_euler = (target - cam.location).to_track_quat('-Z', 'Y').to_euler()
    scene.render.filepath = os.path.join(OUT, f'kragg_{name}.png')
    bpy.ops.render.render(write_still=True)

print('done', OUT)
