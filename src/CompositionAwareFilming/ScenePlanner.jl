# ScenePlanner.jl
# Bridge between scene generation and the view planner: loads a scene from
# SceneGeneration/Scene_<k>.jl, takes one compositional preference per actor,
# runs the planner (exhaustive drone pose search of ViewPlanningCore.jl) with
# those preferences, and draws the result with ExperimentFigures.jl.
#
# The named compositions (one preference per actor) are in
# Compositional_preferences_FPV.jl; the experiments that pick a scene and a
# composition are SceneExperiments/Experiment_<k>.jl. This file only defines
# the preference types and the planning call.
#
# A preference says where an actor should appear in the image and, optionally,
# which side of it the drone should film:
#   on_point(:BR)          the actor's center on that power point (within tol)
#   near_point()           the actor's center on its nearest power point (within tol),
#                          optionally only among some points: near_point(among=[:BL, :BR])
#   in_region(:BR)         the actor's center inside that quadrant of the image
#   off_points()           the actor's center at least OFF_POINT_MIN from every power point
#   anywhere()             no placement rule for this actor (still in frame)
#   ignore()               the actor does not matter: no rule at all, may be out of
#                          frame, and not part of the view reward
# Power points / quadrants: :BL, :BR, :TL, :TR (bottom/top, left/right in the image).
# Keywords on every preference except ignore():
#   anchor = :center | :head
#          the image point the placement rule uses: the actor's body center or
#          the center of its head
#   face = :front | :back | :left | :right | nothing
#          the drone must be in that half-plane of the actor (:front = the side
#          the actor faces), nothing = any side
#   full_frame = true      actor fully inside the image; false = at least partly
#                          visible (some face counted by the PPA)
#
# Shared with every experiment: safety distance, the priority constraint (actor
# 1 is the priority actor: no other actor, ignored ones included, may occlude
# actor 1's point; turn off with priority=false), and the view reward Σ PPA_i
# over the actors that are not ignored, with each actor's Gaussian centered on
# its assigned point (its nearest point when it has none). Two actors may not
# be assigned the same power point.

# (Re)load the planner and the figures when new to this session or changed on disk.
let files = joinpath.(@__DIR__, ["SceneGeneration/CameraModel.jl", "SceneGeneration/SceneDrawing.jl", "ViewPlanningCore.jl",
        "ExperimentFigures.jl"])
    stamp = maximum(mtime, files)
    if !@isdefined(VIEW_PLANNING_CORE_MTIME) || VIEW_PLANNING_CORE_MTIME != stamp
        include(files[end])
        global VIEW_PLANNING_CORE_MTIME = stamp
    end
end
# The planner already loaded the camera model and drawing code; tell
# SceneCommon.jl (included by the scene files) not to load them again.
global SCENE_DRAWING_MTIME = maximum(mtime, joinpath.(@__DIR__, "SceneGeneration", ["CameraModel.jl", "SceneDrawing.jl"]))

using Printf

const SCENE_EXPERIMENTS_DIR = joinpath(@__DIR__, "SceneExperiments")
const ALL_POINTS = [:BL, :BR, :TL, :TR]
const POINT_INDEX = Dict(Symbol(POINT_ABBREV[p.name]) => k for (k, p) in enumerate(POWER_POINTS))
const FACES = (:front, :back, :left, :right)
const ANCHORS = (:center, :head)

# ── Preferences ───────────────────────────────────────────────────────────────
struct ActorPreference
    target::Symbol                 # :point, :near_point, :region, :off_points, :anywhere, :ignore
    point::Int                     # :point / :region: power point / quadrant index (1–4); else 0
    among::Vector{Int}             # :near_point: allowed power points
    tol::Float64                   # :point / :near_point: max image distance to the point
    anchor::Symbol                 # image point the placement uses: :center or :head
    face::Union{Nothing,Symbol}    # side of the actor the drone must film, nothing = any
    full_frame::Bool               # actor fully in the image (true) or at least partly visible
end

function point_index(name::Symbol)
    haskey(POINT_INDEX, name) || error("Unknown power point :$name; use one of $(ALL_POINTS)")
    return POINT_INDEX[name]
end

function check_face(face)
    (face === nothing || face in FACES) || error("Unknown face :$face; use one of $(FACES) or nothing")
    return face
end

function check_anchor(anchor::Symbol)
    anchor in ANCHORS || error("Unknown anchor :$anchor; use one of $(ANCHORS)")
    return anchor
end

on_point(name::Symbol; tol::Float64=ON_POINT_MAX, anchor::Symbol=:center, face=nothing, full_frame::Bool=true) =
    ActorPreference(:point, point_index(name), Int[], tol, check_anchor(anchor), check_face(face), full_frame)
near_point(; among::Vector{Symbol}=ALL_POINTS, tol::Float64=ON_POINT_MAX, anchor::Symbol=:center, face=nothing,
    full_frame::Bool=true) =
    ActorPreference(:near_point, 0, point_index.(among), tol, check_anchor(anchor), check_face(face), full_frame)
in_region(name::Symbol; anchor::Symbol=:center, face=nothing, full_frame::Bool=true) =
    ActorPreference(:region, point_index(name), Int[], 0.0, check_anchor(anchor), check_face(face), full_frame)
off_points(; anchor::Symbol=:center, face=nothing, full_frame::Bool=true) =
    ActorPreference(:off_points, 0, Int[], 0.0, check_anchor(anchor), check_face(face), full_frame)
anywhere(; face=nothing, full_frame::Bool=true) =
    ActorPreference(:anywhere, 0, Int[], 0.0, :center, check_face(face), full_frame)
ignore() = ActorPreference(:ignore, 0, Int[], 0.0, :center, nothing, false)

function describe(p::ActorPreference)
    p.target === :ignore && return "ignored (any pose, not in the view reward)"
    abbrev(k) = POINT_ABBREV[POWER_POINTS[k].name]
    what = p.anchor === :head ? "head" : "center"
    s = p.target === :point ? "$what on $(abbrev(p.point)) (d ≤ $(p.tol))" :
        p.target === :near_point ? "$what on nearest of $(join(abbrev.(p.among), "/")) (d ≤ $(p.tol))" :
        p.target === :region ? "$what in the $(abbrev(p.point)) quadrant" :
        p.target === :off_points ? "$what off all power points (d ≥ $OFF_POINT_MIN)" : "anywhere in frame"
    p.face === nothing || (s *= ", film $(p.face)")
    p.full_frame || (s *= ", partly visible ok")
    return s
end

# ── Image point of an actor ───────────────────────────────────────────────────
# Center of the actor's head in the actor's local frame (area-weighted centroid
# of the mesh's Head_face triangles).
function head_local(mesh::TriMeshStruct)
    fs = filter(f -> f.name === :Head_face, mesh.faces)
    isempty(fs) && error("The actor mesh has no Head_face triangles")
    return sum(f.center .* f.area for f in fs) ./ sum(f.area for f in fs)
end

# Image point (u, v) of actor i that preference p is measured at: its body
# center, or its head center `head` (local frame) projected into the image.
function anchor_uv(p::ActorPreference, setup, pose, i::Int, head)
    p.anchor === :center && return pose.uv[i]
    (x, y), h = setup.xy[i], pose.headings[i]
    c, s = cos(h), sin(h)
    w = [x + c * head[1] - s * head[2], y + s * head[1] + c * head[2], head[3]]
    return project_point(w, pose.drone_pos, pose.yaw)[1:2]
end

# Quadrant k of the image (same order and names as POWER_POINTS) contains (u, v).
function in_quadrant(uv, k::Int)
    u, v = uv
    (0 <= u <= 2IMG.w && 0 <= v <= 2IMG.h) || return false
    pp = POWER_POINTS[k]
    return (pp.u > IMG.w ? u >= IMG.w : u <= IMG.w) && (pp.v > IMG.h ? v >= IMG.h : v <= IMG.h)
end

# ── Constraints and score of one pose ─────────────────────────────────────────
# The drone is in the half-plane of actor i given by `face` (:front = the side
# the actor faces, :left = the actor's left).
function films_face(face, setup, pose, i::Int)
    face === nothing && return true
    a, h = setup.xy[i], pose.headings[i]
    dx, dy = pose.drone_pos[1] - a[1], pose.drone_pos[2] - a[2]
    fwd, left = cos(h) * dx + sin(h) * dy, -sin(h) * dx + cos(h) * dy
    return face === :front ? fwd > 0 : face === :back ? fwd < 0 : face === :left ? left > 0 : left < 0
end

# How many poses pass each stage of preference_score (to explain an infeasible plan).
mutable struct PlanStats
    total::Int
    safe::Int
    framed::Int
    faced::Int
    placed::Int
    priority::Int
end
PlanStats() = PlanStats(0, 0, 0, 0, 0, 0)

# Score of one pose under the actors' preferences, in the form best_over_poses
# expects (objective, ok, assign, scores, errs): constraints first, then each
# actor's power point (0 = none), the priority constraint, and Σ PPA_i over the
# actors that are not ignored. `head` is head_local(mesh), needed only when a
# preference uses anchor = :head.
function preference_score(prefs::Vector{ActorPreference}, setup, pose; priority::Bool=true, stats=nothing,
    head=nothing)
    n = length(prefs)
    fail = placement_fail(n)
    stats === nothing || (stats.total += 1)
    pose.safe || return fail
    stats === nothing || (stats.safe += 1)
    for (i, p) in enumerate(prefs)
        p.target === :ignore && continue
        (p.full_frame ? pose.infull[i] : pose.ppa[i] > 0) || return fail
    end
    stats === nothing || (stats.framed += 1)
    all(films_face(p.face, setup, pose, i) for (i, p) in enumerate(prefs)) || return fail
    stats === nothing || (stats.faced += 1)
    assign = zeros(Int, n)
    errs = zeros(n)
    for (i, p) in enumerate(prefs)
        (p.target === :ignore || p.target === :anywhere) && (errs[i] = nearest_point_error(pose.uv[i]...); continue)
        uv = anchor_uv(p, setup, pose, i, head)
        if p.target === :point
            errs[i] = point_error(uv..., POWER_POINTS[p.point])
            errs[i] <= p.tol || return fail
            assign[i] = p.point
        elseif p.target === :near_point
            k = p.among[argmin([point_error(uv..., POWER_POINTS[q]) for q in p.among])]
            errs[i] = point_error(uv..., POWER_POINTS[k])
            errs[i] <= p.tol || return fail
            assign[i] = k
        elseif p.target === :region
            in_quadrant(uv, p.point) || return fail
            errs[i] = nearest_point_error(uv...)
        elseif p.target === :off_points
            errs[i] = nearest_point_error(uv...)
            errs[i] >= OFF_POINT_MIN || return fail
        end
    end
    used = filter(>(0), assign)
    allunique(used) || return fail                      # one actor per power point
    stats === nothing || (stats.placed += 1)
    a = Tuple(assign)
    (priority && !priority_ok(pose, a[1])) && return fail
    stats === nothing || (stats.priority += 1)
    scores = Tuple(prefs[i].target === :ignore ? 0.0 : actor_score(i, pose, a[i]) for i in 1:n)
    return (objective=sum(scores), ok=true, assign=a, scores=scores, errs=Tuple(errs))
end

# ── Planning ──────────────────────────────────────────────────────────────────
# Planner setup for a list of actors: fixed positions and world headings.
scene_setup(actors::Vector{ActorPlacement}, name::String, tag::String) =
    (name=name, tag=tag, xy=[(a.x, a.y) for a in actors], heading_offset=zeros(length(actors)),
        fixed_heading=Union{Nothing,Float64}[a.heading for a in actors])

# Best drone pose for `setup` under `prefs`, searching every pose of the grid
# (DRONE_XS × DRONE_YS × DRONE_ZS × YAW_OFFSETS) without storing them. Returns
# (best, grid, stats) as best_over_poses does, plus the per-stage counts.
function plan_setup(mesh::TriMeshStruct, setup, prefs::Vector{ActorPreference}; priority::Bool=true)
    length(prefs) == length(setup.xy) ||
        error("$(length(prefs)) preferences given for $(length(setup.xy)) actors; give one per actor")
    stats = PlanStats()
    head = head_local(mesh)
    poses = (evaluate_pose(mesh, setup, [dx, dy, dz], midpoint_yaw(dx, dy, setup.xy) + off; ix=ix, iy=iy)
             for (ix, dx) in enumerate(DRONE_XS), (iy, dy) in enumerate(DRONE_YS), dz in DRONE_ZS, off in YAW_OFFSETS)
    best, grid = best_over_poses(poses, pose -> preference_score(prefs, setup, pose; priority=priority, stats=stats,
        head=head))
    return best, grid, stats
end

# Actors and title of SceneGeneration/Scene_<k>.jl, without drawing the scene.
function load_scene(k::Int)
    file = joinpath(@__DIR__, "SceneGeneration", "Scene_$k.jl")
    isfile(file) || error("No scene file $file")
    global SKIP_SCENE_RENDER = true
    try
        include(file)
    finally
        global SKIP_SCENE_RENDER = false
    end
    # The scene's functions were just defined: call them in the latest world.
    scene_fn = Base.invokelatest(getglobal, @__MODULE__, Symbol("scene_$k"))
    actors = Base.invokelatest(scene_fn)
    title = Base.invokelatest(getglobal, @__MODULE__, Symbol("SCENE_$(k)_TITLE"))
    return actors, title
end

# Plans the drone pose for scene k under `prefs` (one preference per actor, in
# actor order) and saves the experiment figure (World View, FPV, composition Gaussian)
# to SceneExperiments/<file>. `label` is added to the figure title. Returns the
# best pose (best.pose === nothing when no pose meets the preferences).
function plan_scene(k::Int, prefs::Vector{ActorPreference}; priority::Bool=true, ppa_model::Symbol=:smooth,
    file::String="Scene_$(k)_plan.png", label::String="planned with the given preferences")
    actors, title = load_scene(k)
    return plan_actors(actors, title, k, prefs; priority=priority, ppa_model=ppa_model, file=file, label=label)
end

# A composition (see Compositional_preferences_FPV.jl) is a function of the
# number of actors returning (name, prefs, priority): plan scene k with it.
function plan_scene(k::Int, composition::Function; ppa_model::Symbol=:smooth, file::String="Scene_$(k)_plan.png")
    actors, title = load_scene(k)
    c = composition(length(actors))
    println("\nComposition: $(c.name)")
    return plan_actors(actors, title, k, c.prefs; priority=c.priority, ppa_model=ppa_model, file=file, label=c.name)
end

function plan_actors(actors::Vector{ActorPlacement}, title::String, k::Int, prefs::Vector{ActorPreference};
    priority::Bool, ppa_model::Symbol, file::String, label::String)
    setup = scene_setup(actors, title, "Scene$k")
    mesh = build_tri_mesh(OBJ_PATH; part_decay=PART_DECAY)

    println("\n$title")
    for (i, (a, p)) in enumerate(zip(actors, prefs))
        @printf("  A%d at (%.2f, %.2f), heading %.1f°: %s\n", i, a.x, a.y, rad2deg(a.heading), describe(p))
    end
    println("  priority constraint (actor 1): $(priority ? "on" : "off");  PPA model: $ppa_model")

    old_model = PPA_MODEL[]
    PPA_MODEL[] = ppa_model
    best, grid, stats = try
        @time plan_setup(mesh, setup, prefs; priority=priority)
    finally
        PPA_MODEL[] = old_model
    end

    println("  poses: $(stats.total) searched, $(stats.safe) safe, $(stats.framed) framed, $(stats.faced) film the " *
            "requested faces, $(stats.placed) meet the placements, $(stats.priority) meet the priority constraint")
    if best.pose === nothing
        @warn "No drone pose meets the preferences of $title; the first stage that removes every pose is the one to relax."
        return best
    end

    PPA_MODEL[] = ppa_model
    try
        render_experiment(mesh, setup, best.pose, best.assign, "$title: $label",
            "Drone position: best View Reward under the preferences\n(0 = preferences not met)",
            grid, (0.0, maximum(grid)), placement_parts(best), joinpath(SCENE_EXPERIMENTS_DIR, file);
            actor_panel=false, heat_panel=false, gauss_panel=true,
            gauss_actors=[i for (i, p) in enumerate(prefs) if p.target !== :ignore])
    finally
        PPA_MODEL[] = old_model
    end
    return best
end
