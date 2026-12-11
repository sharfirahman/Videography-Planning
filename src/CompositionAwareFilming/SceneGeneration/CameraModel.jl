# CameraModel.jl
# The world, the actor mesh and the drone camera, shared by scene generation
# (this folder) and the view planning experiments (../ViewPlanningCore.jl).
# No plotting and no view reward here.
#
# Camera: standard pinhole convention. Camera frame x_c right, y_c down, z_c
# forward (optical axis); the camera is tilted by TILT about its x-axis (gimbal
# pitch). Image origin at the top-left corner, principal point (CX, CY) = (W, H)
# at the image center: +u right, +v down, u ∈ [0, 2W], v ∈ [0, 2H].

if !@isdefined(ActorMeshTriangulated)
    include(joinpath(@__DIR__, "..", "ActorMeshTriangulated.jl"))
end
if !@isdefined(CompositionalPreferences)
    include(joinpath(@__DIR__, "..", "Compositional_preferences.jl"))
end

using .ActorMeshTriangulated
using .CompositionalPreferences

# ── World and actor mesh ──────────────────────────────────────────────────────
const ROOM_HALF = 8.0            # the room (and drone search area) is [-8, 8] × [-8, 8] m
const SAFETY_DIST = 1.5          # safety: min horizontal drone–actor distance (m)

const OBJ_PATH = joinpath(@__DIR__, "..", "simple_human_rotated_xaxis.obj")
const PART_DECAY = Dict(:Head_face => 2.0, :Body_face => 1.0, :Feet_face => 0.5, :Top_face => 1.5)

struct ActorPlacement
    x::Float64
    y::Float64
    heading::Float64
end

# ── Camera ────────────────────────────────────────────────────────────────────
const TILT = -0.35
const FOCAL_LENGTH = 1.2
const IMG = CompositionalPreferences.IMG_16x9   # 16:9 camera image half-extents
const CX, CY = IMG.w, IMG.h    # principal point: image origin at the top-left corner, u ∈ [0, 2W], v ∈ [0, 2H]

# Rule-of-thirds power points, in image coords as drawn in the FPV panel.
const POWER_POINTS = [
    (name="Bottom-Left", tag="BottomLeft", u=2IMG.w / 3, v=4IMG.h / 3),    # origin top-left, +v is down
    (name="Bottom-Right", tag="BottomRight", u=4IMG.w / 3, v=4IMG.h / 3),
    (name="Top-Left", tag="TopLeft", u=2IMG.w / 3, v=2IMG.h / 3),
    (name="Top-Right", tag="TopRight", u=4IMG.w / 3, v=2IMG.h / 3),
]
const POINT_ABBREV = Dict("Bottom-Left" => "BL", "Bottom-Right" => "BR", "Top-Left" => "TL", "Top-Right" => "TR")

# ── Camera projection (parameterized by drone pose) ───────────────────────────
# Returns (u, v, z_c), z_c = depth.
function project_point(v_world::Vector{Float64}, drone_pos::Vector{Float64}, drone_yaw::Float64)
    dx = v_world[1] - drone_pos[1]
    dy = v_world[2] - drone_pos[2]
    dz = v_world[3] - drone_pos[3]
    bx = dx * cos(drone_yaw) + dy * sin(drone_yaw)     # drone body frame: forward
    by = -dx * sin(drone_yaw) + dy * cos(drone_yaw)    # drone body frame: left
    z_c = bx * cos(TILT) + dz * sin(TILT)              # depth along the optical axis
    x_c = -by                                          # right
    y_c = bx * sin(TILT) - dz * cos(TILT)              # down
    z_safe = max(z_c, 0.1)
    u = FOCAL_LENGTH * x_c / z_safe + CX
    v = FOCAL_LENGTH * y_c / z_safe + CY
    return u, v, z_c
end

function project_or_nothing(v_world::Vector{Float64}, drone_pos::Vector{Float64}, drone_yaw::Float64)
    u, v_, depth = project_point(v_world, drone_pos, drone_yaw)
    depth < 0.05 && return nothing
    return (u, v_)
end

in_image_bounds(u, v_) = 0 <= u <= 2IMG.w && 0 <= v_ <= 2IMG.h
in_frame(u, v_, depth) = depth > 0.05 && in_image_bounds(u, v_)

function actor_center_uv(mesh::TriMeshStruct, x::Float64, y::Float64, z::Float64,
    drone_pos::Vector{Float64}, drone_yaw::Float64)
    return project_point([x, y, z + mesh.height / 2], drone_pos, drone_yaw)
end

function whole_mesh_in_frame(mesh::TriMeshStruct, x::Float64, y::Float64, z::Float64, heading::Float64,
    drone_pos::Vector{Float64}, drone_yaw::Float64)
    world_verts = ActorMeshTriangulated.actor_world_vertices(mesh, x, y, z, heading)
    for v in world_verts
        u, v_, depth = project_point(v, drone_pos, drone_yaw)
        in_frame(u, v_, depth) || return false
    end
    return true
end

# Inverse projection for one image point: follows the camera ray through
# (u, v) and returns the ground (x, y) where it reaches height `zc` (an
# actor's center height), or `nothing` if the ray never gets that low.
function uv_to_ground(u::Float64, v::Float64, zc::Float64, drone_pos::Vector{Float64}, yaw::Float64)
    side, up = -(u - CX) / FOCAL_LENGTH, -(v - CY) / FOCAL_LENGTH   # ray at depth 1 (side = left, up)
    bx = cos(TILT) - up * sin(TILT)                    # undo tilt
    dz = sin(TILT) + up * cos(TILT)
    dx = bx * cos(yaw) - side * sin(yaw)               # undo yaw
    dy = bx * sin(yaw) + side * cos(yaw)
    dz < 0 || return nothing
    t = (zc - drone_pos[3]) / dz
    return (drone_pos[1] + t * dx, drone_pos[2] + t * dy)
end
