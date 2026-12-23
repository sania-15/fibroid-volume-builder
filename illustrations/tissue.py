"""Wet-tissue material for Blender, shared by the renders."""
import bpy

S = 0.05  # scene units per mm
X_MAP, Z_MAP = (-90, 180), (-78, 138)  # start and span in mm of the painted maps


def tissue(name, image=None, colour=(0.7, 0.3, 0.25), bump_image=None, sss=0.35, vessels=0.0, bump=0.25, rough=0.34):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    N, L = m.node_tree.nodes, m.node_tree.links
    b = next(n for n in N if n.type == "BSDF_PRINCIPLED")
    geo = N.new("ShaderNodeNewGeometry")
    sep, com = N.new("ShaderNodeSeparateXYZ"), N.new("ShaderNodeCombineXYZ")
    L.new(geo.outputs["Position"], sep.inputs[0])
    for src, dst, lo, span in (("X", "X", *X_MAP), ("Z", "Y", *Z_MAP)):
        k = N.new("ShaderNodeMapRange")
        k.inputs["From Min"].default_value, k.inputs["From Max"].default_value = lo * S, (lo + span) * S
        L.new(sep.outputs[src], k.inputs["Value"]); L.new(k.outputs[0], com.inputs[dst])

    def tex(path, colour_data):
        t = N.new("ShaderNodeTexImage")
        t.image = bpy.data.images.load(path)
        t.image.colorspace_settings.name = "sRGB" if colour_data else "Non-Color"
        t.extension = "EXTEND"
        L.new(com.outputs[0], t.inputs["Vector"])
        return t.outputs["Color"]

    def noise(scale, detail=6, distortion=0.0):
        n = N.new("ShaderNodeTexNoise")
        n.inputs["Scale"].default_value, n.inputs["Detail"].default_value = scale, detail
        n.inputs["Distortion"].default_value = distortion
        L.new(geo.outputs["Position"], n.inputs["Vector"])
        return n.outputs[0]

    if image:
        col = tex(image, True)
    else:
        c = N.new("ShaderNodeRGB"); c.outputs[0].default_value = (*colour, 1); col = c.outputs[0]
    if vessels:  # thin red lines where a stretched noise crosses its middle value
        d = N.new("ShaderNodeMath"); d.operation = "SUBTRACT"; d.inputs[1].default_value = 0.5
        L.new(noise(0.9, 3, 1.2), d.inputs[0])
        e = N.new("ShaderNodeMath"); e.operation = "ABSOLUTE"; L.new(d.outputs[0], e.inputs[0])
        r = N.new("ShaderNodeMapRange")
        r.inputs["From Min"].default_value, r.inputs["From Max"].default_value = 0.0, 0.012
        r.inputs["To Min"].default_value, r.inputs["To Max"].default_value = vessels, 0
        L.new(e.outputs[0], r.inputs["Value"])
        mix = N.new("ShaderNodeMix"); mix.data_type = "RGBA"
        L.new(r.outputs[0], mix.inputs[0]); L.new(col, mix.inputs[6])
        mix.inputs[7].default_value = (0.35, 0.02, 0.03, 1)
        col = mix.outputs[2]
    L.new(col, b.inputs["Base Color"])
    b.inputs["Subsurface Weight"].default_value = sss
    b.inputs["Subsurface Radius"].default_value = (1.0, 0.25, 0.12)
    b.inputs["Subsurface Scale"].default_value = 0.12
    b.inputs["Coat Weight"].default_value = 0.55
    b.inputs["Coat Roughness"].default_value = 0.12
    rr = N.new("ShaderNodeMapRange")
    rr.inputs["To Min"].default_value, rr.inputs["To Max"].default_value = rough - 0.1, rough + 0.18
    L.new(noise(5), rr.inputs["Value"]); L.new(rr.outputs[0], b.inputs["Roughness"])
    normal = None
    for h, dist, st in ((noise(2.2), 0.10, bump), (noise(14), 0.03, bump * 1.2),
                        (tex(bump_image, False) if bump_image else None, 0.05, 0.4)):
        if h is None:
            continue
        k = N.new("ShaderNodeBump")
        k.inputs["Distance"].default_value, k.inputs["Strength"].default_value = dist, st
        L.new(h, k.inputs["Height"])
        if normal:
            L.new(normal, k.inputs["Normal"])
        normal = k.outputs[0]
    L.new(normal, b.inputs["Normal"])
    if "Coat Normal" in b.inputs:
        L.new(normal, b.inputs["Coat Normal"])
    return m
