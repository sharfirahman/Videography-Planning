# Evaluate_Composition_Metrics.jl
# Composition evaluation of the drone pose each method selects, for the actor
# setups and experiments of Multi_Actor_experiments_Compositional_Preferences.jl.
#
# Methods (all share the candidate poses, the exhaustive search, the actor mesh
# and the hard constraints: safety distance and actors fully in frame):
#   Original PPA   baseline 1 (prior work): max Σ plain PPA, original PPA model
#   Smooth PPA     baseline 2 (ablation):   max Σ plain PPA, smooth PPA model
#   Ours           smooth PPA with the composition term, placement rule and
#                  priority constraint of the experiment
#
# Metrics, for the selected pose of every (setup, experiment, method):
#   d_i      image distance from actor i's center to its target power point
#            (the experiment's assigned point; nearest point for "off" targets)
#   RMSE     sqrt(mean d_i^2) over the actors that should be ON a point
#   success  fraction of actors meeting their target: d_i <= threshold for "on"
#            targets, d_i >= OFF_POINT_MIN for "off" targets
#   PPA      plain PPA (no composition term) of the selected pose, measured
#            with BOTH PPA models so that methods are compared on one scale
#   view1    angle between actor 1's heading and the direction to the drone
#            (0° = drone films actor 1's front, 180° = its back)
# The metrics do not use any method's objective (no σ, no Gaussian), so they do
# not favor the proposed reward.
#
# Results are printed and written to drone_experiments/composition_metrics.csv.

# Reuse the multi-actor setups, placement rules and the shared core without
# running those experiments.
global SKIP_MULTI_ACTOR_RUN = true
try
    include(joinpath(@__DIR__, "Multi_Actor_experiments_Compositional_Preferences.jl"))
finally
    global SKIP_MULTI_ACTOR_RUN = false
end

using Printf

# Experiments evaluated for each setup (as in run_multi_actor_composition_experiments).
const EVAL_EXPERIMENTS = Dict("SideBySide" => [1, 2, 3], "A1PlusX" => [4], "A1MinusX" => [5])
const EVAL_METHODS = ["Original PPA", "Smooth PPA", "Ours"]
const EVAL_OUT = joinpath(@__DIR__, "drone_experiments", "composition_metrics.csv")
const EXP5_REQUIRES_FRONT = true   # Ours, experiment 5: drone must film actor 1's front

# ── Methods ───────────────────────────────────────────────────────────────────
# Runs `f` with the given PPA model and restores the previous one.
function with_model(f::Function, model::Symbol)
    old = PPA_MODEL[]
    PPA_MODEL[] = model
    try
        return f()
    finally
        PPA_MODEL[] = old
    end
end

# Baselines: hard constraints only, reward = Σ plain PPA.
function coverage_only_score(pose)
    n = length(pose.uv)
    (pose.safe && all(pose.infull)) || return placement_fail(n)
    return (objective=sum(pose.ppa), ok=true, assign=ntuple(_ -> 0, n), scores=Tuple(pose.ppa),
        errs=ntuple(_ -> 0.0, n))
end

# Drone in the half-plane actor i faces (it films actor i's front).
function films_front(setup, pose, i::Int)
    a, h = setup.xy[i], pose.headings[i]
    return cos(h) * (pose.drone_pos[1] - a[1]) + sin(h) * (pose.drone_pos[2] - a[2]) > 0
end

# Ours: the experiment's placement rule, priority constraint and composition reward.
# Experiment 5 = experiment 2's rule (+ the front requirement when enabled).
function ours_score(setup, exp_id::Int, pose)
    exp_id == 5 || return framing_score(exp_id, pose)
    (EXP5_REQUIRES_FRONT && !films_front(setup, pose, 1)) && return placement_fail(2)
    return framing_score(2, pose)
end

# ── Targets ───────────────────────────────────────────────────────────────────
# Target of one actor: power point k (0 = none) and how success is judged,
# mode :on (d <= thr), :off (d >= thr) or :none (actor not evaluated).
target(k::Int, mode::Symbol, thr::Float64) = (k=k, mode=mode, thr=thr)

# Each actor's target in an experiment, given the actors' image centers `uv`
# of the evaluated pose. Free choices (which bottom point, actor 2's point) are
# resolved in the method's favor, exactly as the experiment's placement rule does.
function experiment_targets(exp_id::Int, uv)
    if exp_id == 1          # one actor on each bottom point
        best_e, best_pq = Inf, (BOTTOM_POINTS[1], BOTTOM_POINTS[2])
        for p in BOTTOM_POINTS, q in BOTTOM_POINTS
            p == q && continue
            e = point_error(uv[1]..., POWER_POINTS[p]) + point_error(uv[2]..., POWER_POINTS[q])
            e < best_e && ((best_e, best_pq) = (e, (p, q)))
        end
        return [target(best_pq[1], :on, ON_POINT_MAX), target(best_pq[2], :on, ON_POINT_MAX)]
    elseif exp_id in (2, 5) # actor 1 on its preferred point, actor 2 near its nearest point
        return [target(A1_PREF_POINT, :on, ON_POINT_MAX), target(nearest_point(uv[2]...), :on, A2_NEAR_MAX)]
    elseif exp_id == 3      # neither actor on a power point
        return [target(nearest_point(u...), :off, OFF_POINT_MIN) for u in uv]
    elseif exp_id == 4      # actor 1 on Top-Right, actor 2 anywhere
        return [target(TOP_RIGHT, :on, ON_POINT_MAX), target(0, :none, 0.0)]
    end
    error("Unknown experiment $exp_id")
end

# ── Metrics ───────────────────────────────────────────────────────────────────
# Angle (deg) between actor i's heading and the direction from the actor to the drone.
function view_angle_deg(setup, pose, i::Int)
    a, h = setup.xy[i], pose.headings[i]
    θ = atan(pose.drone_pos[2] - a[2], pose.drone_pos[1] - a[1])
    return rad2deg(ActorMeshTriangulated.angular_difference(θ, h))
end

# Plain PPA per actor of a pose under the given PPA model.
plain_ppa(mesh, setup, pose, model::Symbol) =
    with_model(() -> evaluate_pose(mesh, setup, pose.drone_pos, pose.yaw).ppa, model)

function composition_metrics(mesh, setup, exp_id::Int, method::String, pose)
    n = length(setup.xy)
    if pose === nothing     # no feasible pose for this method
        return (setup=setup.tag, exp=exp_id, method=method, feasible=false, targets=fill("-", n),
            d=fill(NaN, n), rmse=NaN, success=NaN, ppa_smooth=fill(NaN, n), ppa_orig=fill(NaN, n),
            view1=NaN, drone=(NaN, NaN, NaN), yaw=NaN)
    end
    tg = experiment_targets(exp_id, pose.uv)
    d = [t.mode === :none ? NaN : point_error(pose.uv[i]..., POWER_POINTS[t.k]) for (i, t) in enumerate(tg)]
    on = [i for (i, t) in enumerate(tg) if t.mode === :on]
    rmse = isempty(on) ? NaN : sqrt(sum(d[i]^2 for i in on) / length(on))
    judged = [i for (i, t) in enumerate(tg) if t.mode !== :none]
    met = [tg[i].mode === :on ? d[i] <= tg[i].thr : d[i] >= tg[i].thr for i in judged]
    success = isempty(met) ? NaN : count(met) / length(met)
    names = [t.mode === :none ? "-" : (t.mode === :off ? "off(" : "") * POINT_ABBREV[POWER_POINTS[t.k].name] *
             (t.mode === :off ? ")" : "") for t in tg]
    return (setup=setup.tag, exp=exp_id, method=method, feasible=true, targets=names, d=d, rmse=rmse,
        success=success, ppa_smooth=plain_ppa(mesh, setup, pose, :smooth),
        ppa_orig=plain_ppa(mesh, setup, pose, :original), view1=view_angle_deg(setup, pose, 1),
        drone=Tuple(pose.drone_pos), yaw=rad2deg(pose.yaw))
end

# ── Output ────────────────────────────────────────────────────────────────────
fmt(x::Real; digits=3) = isnan(x) ? "-" : string(round(x, digits=digits))

function print_metrics(rows)
    @printf("\n%-11s %-4s %-13s %-9s %-7s %-7s %-7s %-8s %-13s %-13s %-7s\n", "Setup", "Exp", "Method",
        "Targets", "d1", "d2", "RMSE", "Success", "PPA smooth", "PPA original", "View1°")
    println("-"^112)
    for r in rows
        if !r.feasible
            @printf("%-11s %-4d %-13s  no feasible pose\n", r.setup, r.exp, r.method)
            continue
        end
        @printf("%-11s %-4d %-13s %-9s %-7s %-7s %-7s %-8s %-13s %-13s %-7s\n", r.setup, r.exp, r.method,
            join(r.targets, ","), fmt(r.d[1]), fmt(r.d[2]), fmt(r.rmse), fmt(r.success; digits=2),
            fmt(sum(r.ppa_smooth); digits=4), fmt(sum(r.ppa_orig); digits=4), fmt(r.view1; digits=1))
    end
end

function write_metrics_csv(rows, out::String)
    mkpath(dirname(out))
    open(out, "w") do io
        println(io, "setup,experiment,method,feasible,target1,target2,d1,d2,rmse,success," *
                    "ppa1_smooth,ppa2_smooth,ppa_sum_smooth,ppa1_original,ppa2_original,ppa_sum_original," *
                    "view1_deg,drone_x,drone_y,drone_z,yaw_deg")
        for r in rows
            vals = [r.setup, r.exp, r.method, r.feasible, r.targets[1], r.targets[2], r.d[1], r.d[2], r.rmse,
                r.success, r.ppa_smooth[1], r.ppa_smooth[2], sum(r.ppa_smooth), r.ppa_orig[1], r.ppa_orig[2],
                sum(r.ppa_orig), r.view1, r.drone..., r.yaw]
            println(io, join((v isa Real && !(v isa Bool) && isnan(v) ? "" : string(v) for v in vals), ","))
        end
    end
    println("\n✓ Saved → $out")
end

# ── Run ───────────────────────────────────────────────────────────────────────
function run_composition_evaluation(; out::String=EVAL_OUT)
    mesh = build_tri_mesh(OBJ_PATH; part_decay=PART_DECAY)
    rows = []
    for setup in SETUPS
        exps = get(EVAL_EXPERIMENTS, setup.tag, Int[])
        isempty(exps) && continue
        selected = Dict{Tuple{String,Int},Any}()     # (method, experiment) => selected pose or nothing
        with_model(:smooth) do
            poses = evaluate_poses(mesh, setup)
            println("$(setup.name) (smooth PPA): drone poses evaluated: $(length(poses))")
            smooth_best = best_over_poses(poses, coverage_only_score)[1].pose
            for e in exps
                selected[("Smooth PPA", e)] = smooth_best
                selected[("Ours", e)] = best_over_poses(poses, p -> ours_score(setup, e, p))[1].pose
            end
        end
        with_model(:original) do
            poses = evaluate_poses(mesh, setup)
            println("$(setup.name) (original PPA): drone poses evaluated: $(length(poses))")
            orig_best = best_over_poses(poses, coverage_only_score)[1].pose
            for e in exps
                selected[("Original PPA", e)] = orig_best
            end
        end
        for e in exps, m in EVAL_METHODS
            push!(rows, composition_metrics(mesh, setup, e, m, selected[(m, e)]))
        end
    end
    print_metrics(rows)
    write_metrics_csv(rows, out)
    return rows
end

if !(@isdefined(SKIP_COMPOSITION_EVAL) && SKIP_COMPOSITION_EVAL)
    run_composition_evaluation()
end
