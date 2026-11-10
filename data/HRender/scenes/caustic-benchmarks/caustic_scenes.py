"""Procedural caustic benchmarks using the current SSPM material contract."""

from math import cos, pi, sin, sqrt

from falcor import Camera, PBRTDiffuseMaterial, PointLight, StandardMaterial, Transform, TriangleMesh, float2, float3, float4


def diffuse(name, color):
    material = PBRTDiffuseMaterial(name)
    material.baseColor = float4(*color, 1.0)
    material.doubleSided = True
    return material


def dielectric(name, ior):
    material = StandardMaterial(name)
    material.baseColor = float4(1.0)
    material.roughness = 0.0
    material.metallic = 0.0
    material.specularTransmission = 1.0
    material.indexOfRefraction = ior
    material.doubleSided = True
    return material


def place(builder, name, mesh, material, position=(0.0, 0.0, 0.0), rotation=(0.0, 0.0, 0.0)):
    transform = Transform(translation=float3(*position), rotationEulerDeg=float3(*rotation))
    mesh_id = builder.addTriangleMesh(mesh, material)
    builder.addMeshInstance(builder.addNode(name, transform), mesh_id)


def quad(builder, name, size, material, position, rotation=(0.0, 0.0, 0.0)):
    place(builder, name, TriangleMesh.createQuad(float2(*size)), material, position, rotation)


def spotlight(builder, name, position, target, intensity, angle):
    direction = tuple(end - start for start, end in zip(position, target))
    length = sqrt(sum(axis * axis for axis in direction))
    light = PointLight(name)
    light.position = float3(*position)
    light.direction = float3(*(axis / length for axis in direction))
    light.intensity = float3(*intensity)
    light.openingAngle = angle
    builder.addLight(light)


def camera(builder, position, target):
    view = Camera()
    view.position = float3(*position)
    view.target = float3(*target)
    view.up = float3(0.0, 1.0, 0.0)
    view.focalLength = 66.0
    builder.addCamera(view)
    builder.selectedCamera = view


def lens_focus(builder):
    glass = dielectric("LensGlass", 1.52)
    floor = diffuse("FocusMatte", (0.57, 0.57, 0.57))
    quad(builder, "Focal plane", (4.8, 4.3), floor, (0.0, 0.0, 0.0))
    place(builder, "Solid glass sphere", TriangleMesh.createSphere(0.53, 120, 64), glass, (0.0, 0.89, 0.0))
    spotlight(builder, "Key", (-1.02, 2.82, 0.65), (0.0, 0.77, 0.0), (19.0, 19.0, 19.0), 0.52)
    camera(builder, (2.48, 3.05, 3.91), (0.21, 0.52, -0.1))


def torus(major_radius, minor_radius):
    mesh = TriangleMesh()
    turns, sections = 112, 36
    for i in range(turns + 1):
        u = 2.0 * pi * i / turns
        for j in range(sections + 1):
            v = 2.0 * pi * j / sections
            radius = major_radius + minor_radius * cos(v)
            mesh.addVertex(float3(radius * cos(u), minor_radius * sin(v), radius * sin(u)),
                           float3(cos(v) * cos(u), sin(v), cos(v) * sin(u)),
                           float2(i / turns, j / sections))
    stride = sections + 1
    for i in range(turns):
        for j in range(sections):
            index = i * stride + j
            mesh.addTriangle(index, index + 1, index + stride)
            mesh.addTriangle(index + 1, index + stride + 1, index + stride)
    return mesh


def curved_wall():
    mesh = TriangleMesh()
    segments = 12
    for i in range(segments + 1):
        angle = -1.02 + 2.04 * i / segments
        x, z = 2.0 * sin(angle), -0.16 - 2.0 * cos(angle)
        normal = float3(-sin(angle), 0.0, cos(angle))
        mesh.addVertex(float3(x, 0.0, z), normal, float2(i / segments, 0.0))
        mesh.addVertex(float3(x, 1.18, z), normal, float2(i / segments, 1.0))
    for i in range(segments):
        bottom = 2 * i
        mesh.addTriangle(bottom, bottom + 2, bottom + 1)
        mesh.addTriangle(bottom + 1, bottom + 2, bottom + 3)
    return mesh


def glass_ring(builder, colored):
    glass = dielectric("RingGlass", 1.51)
    floor = diffuse("RingMatte", (0.50, 0.55, 0.61))
    wall = diffuse("CurvedBackdrop", (0.32, 0.37, 0.43))
    quad(builder, "Flat receiver", (4.6, 4.4), floor, (0.0, 0.0, 0.0))
    place(builder, "Curved receiver", curved_wall(), wall)
    place(builder, "Closed glass ring", torus(0.63, 0.21), glass, (0.0, 0.64, 0.0), (10.0, 0.0, -8.0))
    spotlight(builder, "Key", (-1.45, 2.95, 1.08), (0.1, 0.3, -0.25), (25.0, 25.0, 25.0), 0.69)
    fill = (7.0, 3.0, 2.0) if colored else (4.0, 4.0, 4.0)
    spotlight(builder, "Fill", (1.52, 2.4, -0.76), (-0.17, 0.37, 0.12), fill, 0.59)
    camera(builder, (1.88, 2.12, 3.74), (-0.04, 0.38, -0.24))


def wave_surface(width, depth):
    mesh = TriangleMesh()
    columns, rows = 144, 96
    waves = ((0.035, 4.5, 1.7, 0.3), (0.022, -3.3, 5.0, 1.1), (0.014, 8.7, -4.4, 0.45))
    for row in range(rows + 1):
        v = row / rows
        z = depth * (v - 0.5)
        for col in range(columns + 1):
            u = col / columns
            x = width * (u - 0.5)
            y, dx, dz = 0.0, 0.0, 0.0
            for amplitude, kx, kz, phase in waves:
                angle = kx * x + kz * z + phase
                y += amplitude * sin(angle)
                slope = amplitude * cos(angle)
                dx += kx * slope
                dz += kz * slope
            inv_length = 1.0 / sqrt(1.0 + dx * dx + dz * dz)
            mesh.addVertex(float3(x, y, z), float3(-dx * inv_length, inv_length, -dz * inv_length), float2(u, v))
    stride = columns + 1
    for row in range(rows):
        for col in range(columns):
            index = row * stride + col
            mesh.addTriangle(index, index + stride, index + 1)
            mesh.addTriangle(index + 1, index + stride, index + stride + 1)
    return mesh


def courtyard_pool(builder):
    water = dielectric("WaterPhysical", 1.333)
    tile = diffuse("PoolTile", (0.60, 0.73, 0.72))
    plaster = diffuse("PoolWall", (0.49, 0.59, 0.60))
    deck = diffuse("Sandstone", (0.53, 0.45, 0.34))
    quad(builder, "Deep floor", (3.9, 4.1), tile, (1.05, -1.06, 0.0))
    quad(builder, "Shallow floor", (2.1, 4.1), tile, (-1.95, -0.48, 0.0))
    quad(builder, "Step riser", (0.58, 4.1), plaster, (-0.9, -0.77, 0.0), (0.0, 0.0, -90.0))
    quad(builder, "Far wall", (6.0, 1.28), plaster, (0.0, -0.42, -2.05), (90.0, 0.0, 0.0))
    quad(builder, "Near wall", (6.0, 1.28), plaster, (0.0, -0.42, 2.05), (-90.0, 0.0, 0.0))
    quad(builder, "Left wall", (1.28, 4.1), plaster, (-3.0, -0.42, 0.0), (0.0, 0.0, -90.0))
    quad(builder, "Right wall", (1.28, 4.1), plaster, (3.0, -0.42, 0.0), (0.0, 0.0, 90.0))
    quad(builder, "Far deck", (7.0, 0.6), deck, (0.0, 0.22, -2.35))
    quad(builder, "Near deck", (7.0, 0.6), deck, (0.0, 0.22, 2.35))
    quad(builder, "Left deck", (0.5, 4.1), deck, (-3.25, 0.22, 0.0))
    quad(builder, "Right deck", (0.5, 4.1), deck, (3.25, 0.22, 0.0))
    place(builder, "Wave interface", wave_surface(6.0, 4.1), water)
    spotlight(builder, "Pool key", (-3.2, 5.45, 2.15), (0.0, -0.6, 0.0), (102.0, 102.0, 102.0), 0.80)
    camera(builder, (6.45, 5.85, 8.05), (0.0, -0.38, -0.08))
