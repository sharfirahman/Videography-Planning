# SceneCommon.jl
# Shared helpers for the scene files Scene_1.jl … Scene_9.jl: actor placement
# helpers, a random scene generator that only needs the number of actors, and a
# renderer that draws a scene with the World View and FPV panels of
# SceneDrawing.jl (no view reward is loaded).
#
# Scene generation only: no view reward is computed. The drone pose of a scene
# is not optimized either; scene_drone() places it from a fixed direction
# (SCENE_VIEW_BEARING, altitude SCENE_DRONE_Z) as close to the actors as the
# framing allows, looking at their centroid.
#
# Room: the square [-ROOM_HALF, ROOM_HALF]^2 (ROOM_HALF from CameraModel.jl, the
# same 16 m × 16 m area as the drone pose grid).
# Headings are world angles: 0 = facing +x, π = facing -x.

# (Re)load the camera model and the drawing code when new to this session or
# changed on disk.
let files = joinpath.(@__DIR__, ["CameraModel.jl", "SceneDrawing.jl"])
    stamp = maximum(mtime, files)
    if !@isdefined(SCENE_DRAWING_MTIME) || SCENE_DRAWING_MTIME != stamp
        include(files[end])
        global SCENE_DRAWING_MTIME = stamp
    end
end

using Random

const CORNER_INSET = 2.0                 # "corner" actors stand this far in from the walls
const SCENE_DRONE_Z = 3.0                # drone altitude in every scene (m)
const SCENE_VIEW_BEARING = -π / 4        # drone sits on the (+x, -y) side of the actors' centroid
const FRAME_MARGIN = 0.05                # keep actors this fraction of the image size away from its edges
const SCENE_FIG_DIR = joinpath(@__DIR__, "figures")

const FACING_PLUS_X = 0.0
const FACING_MINUS_X = Float64(π)

# Ground position of a room corner, sx, sy ∈ {-1, +1}, inset from the walls.
room_corner(sx::Int, sy::Int) = (sx * (ROOM_HALF - CORNER_INSET), sy * (ROOM_HALF - CORNER_INSET))

# Heading that points an actor at `from` toward the point `to`.
heading_towards(from, to) = atan(to[2] - from[2], to[1] - from[1])

# Heading that points an actor at `from` directly away from the point `to`.
heading_away(from, to) = heading_towards(from, to) + π

actor_at(xy, heading) = ActorPlacement(Float64(xy[1]), Float64(xy[2]), Float64(heading))

# ── Random scene: the user only gives the number of actors ────────────────────
# n actors at random ground positions with random headings, at least `min_sep`
# apart. With `in_view = true` the actors must also fit in one frame: every new
# actor is kept only if scene_drone() still finds a drone pose inside the room
# that frames all actors so far. `seed` makes the scene reproducible.
function random_scene(n::Int; seed::Int=n, min_sep::Float64=1.5, in_view::Bool=true,
    mesh::TriMeshStruct=scene_mesh(), max_tries::Int=100_000)
    rng = MersenneTwister(seed)
    lo, hi = -ROOM_HALF + 1.0, ROOM_HALF - 1.0
    actors = ActorPlacement[]
    tries = 0
    while length(actors) < n
        (tries += 1) > max_tries && error("random_scene: could not place $n actors (seed $seed); lower min_sep or set in_view=false")
        x, y = lo + (hi - lo) * rand(rng), lo + (hi - lo) * rand(rng)
        h = -π + 2π * rand(rng)
        all(hypot(x - a.x, y - a.y) >= min_sep for a in actors) || continue
        candidate = [actors; ActorPlacement(x, y, h)]
        (!in_view || scene_drone(candidate; mesh=mesh) !== nothing) || continue
        push!(actors, candidate[end])
    end
    return actors
end

# ── Drone pose of a scene ─────────────────────────────────────────────────────
# Every vertex of the actor is inside the image, `margin` (fraction of the
# image size) away from its edges.
function in_frame_margin(mesh::TriMeshStruct, a::ActorPlacement, drone_pos::Vector{Float64}, drone_yaw::Float64,
    margin::Float64)
    mu, mv = margin * 2IMG.w, margin * 2IMG.h
    for v in ActorMeshTriangulated.actor_world_vertices(mesh, a.x, a.y, 0.0, a.heading)
        u, v_, depth = project_point(v, drone_pos, drone_yaw)
        (depth > 0.05 && mu <= u <= 2IMG.w - mu && mv <= v_ <= 2IMG.h - mv) || return false
    end
    return true
end

# Drone pose (position, yaw) for a scene: the drone sits at SCENE_DRONE_Z on the
# SCENE_VIEW_BEARING side of the actors' centroid, looking at the centroid, at
# the smallest distance (0.1 m steps) where every actor is framed with
# FRAME_MARGIN and at least SAFETY_DIST from the drone. When no such pose stays
# inside the room (actors spread far apart), the margin is dropped (actors only
# fully in frame); `nothing` if even that fails.
function scene_drone(actors::Vector{ActorPlacement}; mesh::TriMeshStruct=scene_mesh(), step::Float64=0.1)
    cx = sum(a.x for a in actors) / length(actors)
    cy = sum(a.y for a in actors) / length(actors)
    dir = (cos(SCENE_VIEW_BEARING), sin(SCENE_VIEW_BEARING))
    yaw = atan(-dir[2], -dir[1])                       # looking back at the centroid
    for margin in (FRAME_MARGIN, 0.0)
        for d in step:step:4ROOM_HALF
            pos = [cx + d * dir[1], cy + d * dir[2], SCENE_DRONE_Z]
            (abs(pos[1]) <= ROOM_HALF && abs(pos[2]) <= ROOM_HALF) || break   # left the room: next margin
            all(hypot(pos[1] - a.x, pos[2] - a.y) >= SAFETY_DIST for a in actors) || continue
            all(in_frame_margin(mesh, a, pos, yaw, margin) for a in actors) && return (pos=pos, yaw=yaw)
        end
    end
    return nothing
end

# ── Rendering ─────────────────────────────────────────────────────────────────
const _SCENE_MESH = Ref{Union{Nothing,TriMeshStruct}}(nothing)
# The actor mesh, loaded once.
function scene_mesh()
    _SCENE_MESH[] === nothing && (_SCENE_MESH[] = build_tri_mesh(OBJ_PATH; part_decay=PART_DECAY))
    return _SCENE_MESH[]
end

# Draws a scene (World View + FPV) and saves it to figures/<file>. The drone
# pose is scene_drone(actors) unless `drone_pos` and `drone_yaw` are given.
# Prints the drone pose and each actor's pose and whether it is fully in the image.
function render_scene(title::String, actors::Vector{ActorPlacement}, file::String;
    drone_pos::Union{Nothing,Vector{Float64}}=nothing, drone_yaw::Union{Nothing,Float64}=nothing)
    mesh = scene_mesh()
    if drone_pos === nothing || drone_yaw === nothing
        pose = scene_drone(actors; mesh=mesh)
        pose === nothing && error("render_scene: no drone pose inside the room frames all actors of \"$title\"")
        drone_pos, drone_yaw = pose.pos, pose.yaw
    end
    p_world = build_world_view(mesh, actors, drone_pos, drone_yaw)
    uv = [actor_center_uv(mesh, a.x, a.y, 0.0, drone_pos, drone_yaw)[1:2] for a in actors]
    p_fpv = build_fpv_view(mesh, actors, drone_pos, drone_yaw, uv, ())   # no power point assigned
    fig = plot(p_world, p_fpv, layout=(1, 2), size=(1500, 620), plot_title=title,
        plot_titlefontsize=12, plot_titlevspan=0.08)
    mkpath(SCENE_FIG_DIR)
    out = joinpath(SCENE_FIG_DIR, file)
    savefig(fig, out)
    println("✓ Saved → $out")
    println("    drone: (x, y, z) = ($(round(drone_pos[1], digits=2)), $(round(drone_pos[2], digits=2)), " *
            "$(drone_pos[3]))  yaw = $(round(rad2deg(drone_yaw), digits=1))°")
    for (i, a) in enumerate(actors)
        inview = whole_mesh_in_frame(mesh, a.x, a.y, 0.0, a.heading, drone_pos, drone_yaw)
        println("    A$i: (x, y) = ($(round(a.x, digits=2)), $(round(a.y, digits=2)))  heading = " *
                "$(round(rad2deg(a.heading), digits=1))°  $(inview ? "fully in frame" : "NOT fully in frame")")
    end
    return fig
end
