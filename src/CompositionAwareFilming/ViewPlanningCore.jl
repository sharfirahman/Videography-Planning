# ViewPlanningCore.jl
# Shared view reward, constraints and drone pose search for the
# composition-aware view planning experiments (any number of actors). No
# plotting: the experiment figures are in ExperimentFigures.jl, which the
# experiment files include (it includes this file).
#
# Built on SceneGeneration/CameraModel.jl (world, actor mesh, camera
# projection, power points).
#
# View reward of a drone pose = Σ_i PPA_i over the actors, with
#   PPA_i = Σ_faces ω · γ · D · g
#   ω = heading weight exp(-a · |θ_i - 0|) (face_dynamic_weight)
#   γ = visibility gate (face toward the camera, all 3 vertices in front of the
#       camera and inside the image)
#   D = pixel density term A_face * sqrt(A_fov / A_face) = sqrt(A_face * A_fov)
#       (A_face: 3D face area, A_fov: projected image area)
#   g = exp(-d^2 / (2σ_i^2)), Gaussian centered at the actor's preferred power
#       point (d = image distance from the face to the point; each face's
#       nearest point when the actor has none), σ_i = point_sigma(i)
# "plain PPA" is Σ ω · γ · D, without g.
#
# Constraints shared by every experiment (rejected poses score 0):
#   safety:    drone at least SAFETY_DIST from every actor, horizontally
#   framing:   actors fully inside the image (experiments may relax this)
#   placement: experiment-specific rule on the actors' centers (on a power point
#              = within ON_POINT_MAX of it, off = at least OFF_POINT_MIN from all)
#   priority:  every visible face of every non-priority actor has
#              1 - exp(-d^2 / (2σ_1^2)) >= PRIORITY_AWAY_MIN, d measured to actor
#              1's point (or the power point nearest actor 1's center)
# The drone pose (position, yaw = direction to the actors' midpoint + offset)
# is chosen by exhaustive search for the largest view reward.

include(joinpath(@__DIR__, "SceneGeneration", "CameraModel.jl"))

using LinearAlgebra

const POINT_SIGMA = (0.2, 0.5)   # width of the power-point Gaussian per actor (actor 1, actor 2, ...), image units
# σ of actor i; actors beyond the listed ones use the last σ (actor 2's).
point_sigma(i::Int) = POINT_SIGMA[min(i, length(POINT_SIGMA))]
const PRIORITY_AWAY_MIN = 0.5    # priority: every non-priority face needs 1 - g >= this to actor 1's point
const OFF_POINT_MIN = 0.1        # placement: min distance from every power point to count as "off"
const ON_POINT_MAX = 0.05        # placement: max distance from its power point to count as "on" it

# Drone poses searched: ground position, yaw offset from the direction to the
# actors' midpoint, and altitude.
const DRONE_XS = range(-ROOM_HALF, ROOM_HALF, length=65)
const DRONE_YS = range(-ROOM_HALF, ROOM_HALF, length=65)
const YAW_OFFSETS = deg2rad.(-30.0:5.0:30.0)   # yaw turns around the direction to the actors' midpoint
const DRONE_ZS = 1.5:0.25:4.0                  # drone altitudes (0.25 m steps)

const Tri = NamedTuple{(:c, :u, :v),NTuple{3,Float64}}

# ── Actor headings and drone yaw ──────────────────────────────────────────────
# Heading of an actor at (ax, ay) that faces the drone, turned by `offset`.
facing(ax::Float64, ay::Float64, drone_pos::Vector{Float64}, offset::Float64) =
    atan(drone_pos[2] - ay, drone_pos[1] - ax) + offset

# Heading of actor i in a setup: its fixed world heading, or facing the drone
# (+ heading_offset).
actor_heading(setup, i::Int, ax::Float64, ay::Float64, drone_pos::Vector{Float64}) =
    setup.fixed_heading[i] === nothing ? facing(ax, ay, drone_pos, setup.heading_offset[i]) : setup.fixed_heading[i]

# Yaw that points the drone at the midpoint of the actors at `xy`.
function midpoint_yaw(dx::Float64, dy::Float64, xy)
    mid_x = sum(a[1] for a in xy) / length(xy)
    mid_y = sum(a[2] for a in xy) / length(xy)
    return atan(mid_y - dy, mid_x - dx)
end

# ── View reward (PPA) ─────────────────────────────────────────────────────────
function shoelace_signed(pts::Vector)
    n = length(pts)
    A = 0.0
    for i in 1:n
        j = mod1(i + 1, n)
        A += pts[i][1] * pts[j][2] - pts[j][1] * pts[i][2]
    end
    return A / 2.0
end

# Per-face view contributions ω · γ · D of one actor, with the image position
# (u, v) of each face's projected centroid (only faces that count).
function smooth_ppa_triangles(mesh::TriMeshStruct, x::Float64, y::Float64, z::Float64, heading::Float64,
    drone_pos::Vector{Float64}, drone_yaw::Float64)
    actor_pos = [x, y]
    world_verts = ActorMeshTriangulated.actor_world_vertices(mesh, x, y, z, heading)
    tris = Tri[]
    c, s = cos(heading), sin(heading)
    for face in mesh.faces
        n_world = [face.normal[1] * c - face.normal[2] * s, face.normal[1] * s + face.normal[2] * c, face.normal[3]]
        weight = ActorMeshTriangulated.face_dynamic_weight(face, heading, actor_pos, drone_pos[1:2])   # ω

        face_pos = sum(world_verts[idx] for idx in face.corner_indices) / length(face.corner_indices)
        is_occ = -dot(n_world, face_pos .- drone_pos) <= 0.0     # back-facing
        uv = Vector{Vector{Float64}}()
        vis_n = 0
        for idx in face.corner_indices
            u, v_, depth = project_point(world_verts[idx], drone_pos, drone_yaw)
            push!(uv, [u, v_])
            (!is_occ && depth > 0.05 && in_image_bounds(u, v_)) && (vis_n += 1)
        end
        vis_n >= length(face.corner_indices) || continue           # γ = 0
        A_fov = abs(shoelace_signed(uv))                           # projected image area
        density = sqrt(face.area * A_fov)                          # D = A_face * sqrt(A_fov / A_face)
        contribution = weight * vis_n * density
        contribution > 0 && push!(tris, (c=contribution, u=sum(p[1] for p in uv) / 3, v=sum(p[2] for p in uv) / 3))
    end
    return tris
end

# Original PPA (reference-space formula from StaticPPA_OrigVsSmooth_FOV.jl):
# per face, with dist = face center - drone and ĥ the drone's horizontal heading,
#   cov = |dist · ĥ| · (-dist · n) · 1[-dist · n > 0] / ‖dist‖⁴
#   contribution = ω · A_face · sqrt(cov)
# counted only when the actor's center is in the frame (target detected). Each
# face's image position (u, v) is its projected center, used by the
# composition Gaussian.
function original_ppa_triangles(mesh::TriMeshStruct, x::Float64, y::Float64, z::Float64, heading::Float64,
    drone_pos::Vector{Float64}, drone_yaw::Float64)
    tris = Tri[]
    u_c, v_c, depth_c = actor_center_uv(mesh, x, y, z, drone_pos, drone_yaw)
    in_frame(u_c, v_c, depth_c) || return tris                  # target not detected
    actor_pos = [x, y]
    h = [cos(drone_yaw), sin(drone_yaw), 0.0]
    for face in mesh.faces
        face_pos = ActorMeshTriangulated.actor_world_face_center(mesh, face, x, y, z, heading)
        n_world = ActorMeshTriangulated.actor_world_normal(face, heading)
        weight = ActorMeshTriangulated.face_dynamic_weight(face, heading, actor_pos, drone_pos[1:2])   # ω
        dist = face_pos .- drone_pos
        d4 = norm(dist)^4
        d4 < 1e-6 && continue
        facing_cam = -dot(dist, n_world)
        facing_cam > 0.0 || continue                                # back-facing
        cov = abs(dot(dist, h)) * facing_cam / d4
        contribution = weight * face.area * sqrt(cov)
        u, v, _ = project_point(face_pos, drone_pos, drone_yaw)
        contribution > 0 && push!(tris, (c=contribution, u=u, v=v))
    end
    return tris
end

# Which PPA the experiments use: :smooth (smooth_ppa_triangles, default) or
# :original (original_ppa_triangles).
const PPA_MODEL = Ref(:smooth)
face_contributions(args...) = PPA_MODEL[] === :original ? original_ppa_triangles(args...) : smooth_ppa_triangles(args...)

# Plain PPA: the sum of all face contributions (no composition term).
smooth_ppa_value(tris) = sum((t.c for t in tris); init=0.0)

# PPA of actor i with the composition term inside, per face, measured to power
# point k (0 = each face's nearest point).
smooth_ppa_value(tris, i::Int, k::Int=0) =
    sum((t.c * artistic_term(i, (t.u, t.v), k) for t in tris); init=0.0)

point_error(u::Float64, v::Float64, p) = sqrt((p.u - u)^2 + (p.v - v)^2)
nearest_point_error(u::Float64, v::Float64) = minimum(point_error(u, v, p) for p in POWER_POINTS)
nearest_point(u::Float64, v::Float64) = argmin([point_error(u, v, p) for p in POWER_POINTS])

center_gaussian(d::Float64, σ::Float64) = exp(-d^2 / (2 * σ^2))

# Distance of (u, v) from power point k, or from the nearest one (k = 0).
point_distance(uv, k::Int) = k > 0 ? point_error(uv..., POWER_POINTS[k]) : nearest_point_error(uv...)

# Composition term of actor i: g = exp(-d^2 / (2σ_i^2)), d the distance of
# image point `uv` from power point k (or the nearest one, k = 0).
artistic_term(i::Int, uv, k::Int=0) = center_gaussian(point_distance(uv, k), point_sigma(i))

# Actor i's PPA in an evaluated pose, measured to power point k (0 = nearest);
# pose.appa[i][k + 1] holds smooth_ppa_value(tris, i, k).
actor_score(i::Int, pose, k::Int=0) = pose.appa[i][k+1]

# Every actor's PPA for a pose, actor i measured to its point assign[i].
actor_ppas(pose, assign) = Tuple(actor_score(i, pose, assign[i]) for i in eachindex(pose.appa))

# ── Priority constraint ───────────────────────────────────────────────────────
# Actor 1's spot, which the other actors must not occlude: actor 1's point k1,
# or the power point nearest actor 1's center when it has none (k1 = 0).
priority_point(uv1, k1::Int) = k1 > 0 ? k1 : nearest_point(uv1...)

# Largest g = exp(-d^2 / (2σ_1^2)) over a set of faces, d to power point k
# (actor 1's σ: it measures how far another actor stays from actor 1's spot).
max_point_g(tris, k::Int) = maximum((center_gaussian(point_error(t.u, t.v, POWER_POINTS[k]), POINT_SIGMA[1]) for t in tris); init=0.0)

# Every visible face of every non-priority actor has 1 - g >= PRIORITY_AWAY_MIN
# to actor 1's spot (always true with a single actor).
function priority_ok(pose, k1::Int=0)
    length(pose.uv) > 1 || return true
    k = priority_point(pose.uv[1], k1)
    return all(1 - pose.maxg[i][k] >= PRIORITY_AWAY_MIN for i in 2:length(pose.uv))
end

# ── Pose evaluation and search ────────────────────────────────────────────────
# Evaluates one drone pose for an actor setup: each actor's heading, plain PPA,
# PPA with the composition term (for every power point choice), image center,
# visibility flags, and the safety check.
function evaluate_pose(mesh::TriMeshStruct, setup, drone_pos::Vector{Float64}, yaw::Float64; ix::Int=0, iy::Int=0)
    xy = setup.xy
    headings = [actor_heading(setup, i, a[1], a[2], drone_pos) for (i, a) in enumerate(xy)]
    centers = [actor_center_uv(mesh, a[1], a[2], 0.0, drone_pos, yaw) for a in xy]
    infront = [c[3] > 0.05 for c in centers]
    tris = [infront[i] ? face_contributions(mesh, a[1], a[2], 0.0, h, drone_pos, yaw) : Tri[]
            for (i, (a, h)) in enumerate(zip(xy, headings))]
    ppa = [smooth_ppa_value(t) for t in tris]                                          # plain PPA
    appa = [[smooth_ppa_value(t, i, k) for k in 0:length(POWER_POINTS)] for (i, t) in enumerate(tris)]  # k = 0..4
    maxg = [[max_point_g(t, k) for k in eachindex(POWER_POINTS)] for t in tris]          # for the priority constraint
    infull = [infront[i] && whole_mesh_in_frame(mesh, a[1], a[2], 0.0, h, drone_pos, yaw)
              for (i, (a, h)) in enumerate(zip(xy, headings))]
    uv = [c[1:2] for c in centers]
    safe = all(hypot(drone_pos[1] - a[1], drone_pos[2] - a[2]) >= SAFETY_DIST for a in xy)
    return (ix=ix, iy=iy, drone_pos=drone_pos, yaw=yaw, headings=headings, ppa=ppa, appa=appa, maxg=maxg,
        uv=uv, safe=safe, infront=infront, infull=infull)
end

function evaluate_poses(mesh::TriMeshStruct, setup)
    poses = NamedTuple[]
    for (ix, dx) in enumerate(DRONE_XS), (iy, dy) in enumerate(DRONE_YS), dz in DRONE_ZS, off in YAW_OFFSETS
        yaw = midpoint_yaw(dx, dy, setup.xy) + off
        push!(poses, evaluate_pose(mesh, setup, [dx, dy, dz], yaw; ix=ix, iy=iy))
    end
    return poses
end

placement_fail(n::Int) = (objective=0.0, ok=false, assign=ntuple(_ -> 0, n), scores=ntuple(_ -> 0.0, n),
    errs=ntuple(_ -> 0.0, n))

# Scores one pose once an experiment's placement rule has produced the actors'
# assigned points `assign` (0 = none): applies the priority constraint and
# returns the view reward Σ PPA_i.
function placement_result(pose, assign)
    n = length(pose.uv)
    priority_ok(pose, assign[1]) || return placement_fail(n)
    scores = actor_ppas(pose, assign)
    errs = Tuple(point_distance(pose.uv[i], assign[i]) for i in 1:n)
    return (objective=sum(scores), ok=true, assign=assign, scores=scores, errs=errs)
end

# The pose with the largest view reward under an experiment's score function
# `score(pose)` (returns objective, ok, assign, scores, errs), plus a heatmap of
# the best reward per drone ground position (0 where no pose is feasible).
function best_over_poses(poses, score)
    grid = zeros(length(DRONE_YS), length(DRONE_XS))
    best = (objective=-Inf, pose=nothing, assign=(), scores=(), errs=())
    for pose in poses
        r = score(pose)
        r.ok || continue
        grid[pose.iy, pose.ix] = max(grid[pose.iy, pose.ix], r.objective)
        r.objective > best.objective && (best = (objective=r.objective, pose=pose, assign=r.assign, scores=r.scores, errs=r.errs))
    end
    return best, grid
end
