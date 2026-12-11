# ExperimentFigures.jl
# Figures and console summaries of the view planning experiments: the
# four-panel experiment figure (World View, FPV, drone heatmap, actor heatmap)
# and the per-actor placement summary. Display only: nothing here changes the
# selected drone pose.
#
# Includes ViewPlanningCore.jl (reward, constraints, pose search) and
# SceneGeneration/SceneDrawing.jl (World View and FPV panels).

include(joinpath(@__DIR__, "ViewPlanningCore.jl"))
include(joinpath(@__DIR__, "SceneGeneration", "SceneDrawing.jl"))

# Actor ground positions swept by the actor heatmaps (drone held fixed).
const ACTOR_GRID_XS = range(-ROOM_HALF, ROOM_HALF, length=81)
const ACTOR_GRID_YS = range(-ROOM_HALF, ROOM_HALF, length=81)

# Heatmap axes match the World View's ground grid: ±(ROOM_HALF + 1) = ±9 m, ticks every 3 m.
const HEAT_LIMS = (-ROOM_HALF - 1.0, ROOM_HALF + 1.0)
const HEAT_TICKS = -9:3:9

# Display only: pads a ground grid (rows = ys, columns = xs) with zero cells out
# to HEAT_LIMS, so the heatmap fills the whole axes (0 = the drone/actor cannot
# be there: outside the room). Returns the padded (xs, ys, grid).
function pad_to_heat_lims(xs, ys, grid)
    nx = round(Int, (HEAT_LIMS[2] - last(xs)) / step(xs))
    ny = round(Int, (HEAT_LIMS[2] - last(ys)) / step(ys))
    pxs = range(first(xs) - nx * step(xs), last(xs) + nx * step(xs), length=length(xs) + 2nx)
    pys = range(first(ys) - ny * step(ys), last(ys) + ny * step(ys), length=length(ys) + 2ny)
    g = zeros(length(pys), length(pxs))
    g[ny+1:ny+length(ys), nx+1:nx+length(xs)] .= grid
    return pxs, pys, g
end

# ── Actor heatmap: drone fixed, actors moved over the ground ──────────────────
# Actor i's PPA (composition term inside, measured to its assigned power point
# k, or the nearest one when k = 0) at every actor ground position, with the
# drone fixed and the actor at its setup heading. 0 where the actor's center is
# behind the camera, and for non-priority actors also where they would occlude
# actor 1's spot `block_k`.
function actor_position_grid(mesh::TriMeshStruct, i::Int, k::Int, setup, drone_pos::Vector{Float64}, yaw::Float64;
    plain_ppa::Bool=false, block_k::Int=0)
    grid = zeros(length(ACTOR_GRID_YS), length(ACTOR_GRID_XS))
    for (jx, x) in enumerate(ACTOR_GRID_XS), (jy, y) in enumerate(ACTOR_GRID_YS)
        _, _, depth = actor_center_uv(mesh, x, y, 0.0, drone_pos, yaw)
        depth > 0.05 || continue
        tris = face_contributions(mesh, x, y, 0.0, actor_heading(setup, i, x, y, drone_pos), drone_pos, yaw)
        blocks = i > 1 && block_k > 0 && 1 - max_point_g(tris, block_k) < PRIORITY_AWAY_MIN
        grid[jy, jx] = blocks ? 0.0 : plain_ppa ? smooth_ppa_value(tris) : smooth_ppa_value(tris, i, k)
    end
    return grid
end

# All actors' PPA maps on one heatmap (each cell shows the largest).
# plain_ppa = true: no composition term and no priority blocking (plain PPA only).
function actor_positions_panel(mesh::TriMeshStruct, setup, pose, actors, assign; plain_ppa::Bool=false)
    n = length(actors)
    spot1 = priority_point(pose.uv[1], assign[1])   # actor 1's spot, which the others must not occlude
    grids = [actor_position_grid(mesh, i, assign[i], setup, pose.drone_pos, pose.yaw;
        plain_ppa=plain_ppa, block_k=plain_ppa ? 0 : spot1) for i in 1:n]
    combined = reduce((a, b) -> max.(a, b), grids)
    hi = max(maximum(combined), 1e-9)
    title = plain_ppa ? "Actor View Reward vs actor position \nplain View Reward, no composition" :
            n == 1 ? "Actor View Reward vs actor position" :
            "Actor View Reward vs actor position "
    # Actor Y on the horizontal axis and Actor X on the vertical one (as in the drone heatmap).
    hxs, hys, hgrid = pad_to_heat_lims(ACTOR_GRID_XS, ACTOR_GRID_YS, combined)
    p = heatmap(hys, hxs, permutedims(hgrid), c=:jet, clims=(0.0, hi), titlefontsize=10, title=title,
        xlabel="Actor Y (m)", ylabel="Actor X (m)", aspect_ratio=:equal,
        xlims=HEAT_LIMS, ylims=HEAT_LIMS, xticks=HEAT_TICKS, yticks=HEAT_TICKS, framestyle=:box, left_margin=12Plots.mm)
    # Where an actor has to stand for its center to land on each power point.
    for (kk, pp) in enumerate(POWER_POINTS)
        g = uv_to_ground(pp.u, pp.v, mesh.height / 2, pose.drone_pos, pose.yaw)
        (g === nothing || !(first(ACTOR_GRID_XS) <= g[1] <= last(ACTOR_GRID_XS)) ||
         !(first(ACTOR_GRID_YS) <= g[2] <= last(ACTOR_GRID_YS))) && continue
        scatter!(p, [g[2]], [g[1]], shape=:diamond, ms=5, mc=:white, msc=:black, label="")
        annotate!(p, g[2] + 0.4, g[1] + 0.4, text(POINT_ABBREV[pp.name], :white, :left, 7))
    end
    scatter!(p, [pose.drone_pos[2]], [pose.drone_pos[1]], shape=:rect, ms=8, mc=:white, msc=:black, label="")
    quiver!(p, [pose.drone_pos[2]], [pose.drone_pos[1]], quiver=([0.9 * sin(pose.yaw)], [0.9 * cos(pose.yaw)]), color=:white, lw=2.5)
    for (j, a) in enumerate(actors)
        scatter!(p, [a.y], [a.x], shape=:circle, ms=7, mc=:white, msc=:black, label="")
        annotate!(p, a.y + 0.5, a.x - 0.6, text("A$j", :white, :left, 8))
    end
    return p
end

# Display only: keeps the connected region of feasible cells (value > 0,
# 8-connected) that contains cell (iy, ix), the best pose; every other cell is
# set to 0. The search and the best pose are not affected.
function main_region_only(grid, iy::Int, ix::Int)
    out = zeros(size(grid))
    grid[iy, ix] > 0 || return out
    stack = [(iy, ix)]
    seen = falses(size(grid))
    seen[iy, ix] = true
    while !isempty(stack)
        (r, c) = pop!(stack)
        out[r, c] = grid[r, c]
        for dr in -1:1, dc in -1:1
            rr, cc = r + dr, c + dc
            (1 <= rr <= size(grid, 1) && 1 <= cc <= size(grid, 2)) || continue
            (!seen[rr, cc] && grid[rr, cc] > 0) || continue
            seen[rr, cc] = true
            push!(stack, (rr, cc))
        end
    end
    return out
end

# ── Composition Gaussian in the image ─────────────────────────────────────────
# The image plane (u ∈ [0, 2W], v ∈ [0, 2H], origin top-left) colored by each
# actor's composition term g = exp(-d^2 / (2σ_i^2)), d the distance to the
# actor's power point (assign[i], or its nearest point when 0); where two
# actors' Gaussians overlap the larger g is shown. A circle of radius σ_i
# around each point shows the width. Only the actors in `shown` are drawn.
const GAUSS_CIRCLE_COLORS = (:white, :magenta, :cyan, :yellow, :lime)

function gaussian_panel(pose, assign, shown)
    us = range(0.0, 2IMG.w, length=201)
    vs = range(0.0, 2IMG.h, length=113)
    G = zeros(length(vs), length(us))
    centers = Tuple{Int,Int}[]                      # (actor, power point)
    for i in shown
        k = assign[i] > 0 ? assign[i] : nearest_point(pose.uv[i]...)
        push!(centers, (i, k))
        pp, σ = POWER_POINTS[k], point_sigma(i)
        for (jv, v) in enumerate(vs), (ju, u) in enumerate(us)
            G[jv, ju] = max(G[jv, ju], center_gaussian(hypot(u - pp.u, v - pp.v), σ))
        end
    end
    p = heatmap(us, vs, G, c=:jet, clims=(0.0, 1.0), yflip=true, aspect_ratio=:equal,
        xlims=(0, 2IMG.w), ylims=(0, 2IMG.h), title="Composition Gaussian g per actor\n(circle radius = σ)",
        titlefontsize=10, xlabel="u (image units)", ylabel="v (image units)", framestyle=:box, legend=false,
        colorbar=true, colorbar_title="g")
    draw_thirds_and_centers!(p, [pose.uv[i] for i in shown], ())
    θ = range(0, 2π, length=120)
    for (n, (i, k)) in enumerate(centers)
        pp, σ = POWER_POINTS[k], point_sigma(i)
        col = GAUSS_CIRCLE_COLORS[mod1(n, length(GAUSS_CIRCLE_COLORS))]
        plot!(p, pp.u .+ σ .* cos.(θ), pp.v .+ σ .* sin.(θ), color=col, lw=2, label="")
        annotate!(p, pp.u, pp.v - 0.06, text("A$i: σ = $(point_sigma(i))", col, :center, 8))
    end
    return p
end

# ── One experiment figure ─────────────────────────────────────────────────────
# `assign` is each actor's power point (0 = none), used by the actor heatmap;
# `parts` are the per-actor summaries printed to the console.
function render_experiment(mesh::TriMeshStruct, setup, pose, assign, title::String, heat_title::String,
    grid, clims, parts, out_file::String; plain_ppa::Bool=false, main_region::Bool=false, actor_panel::Bool=true,
    heat_panel::Bool=true, gauss_panel::Bool=false, gauss_actors=nothing)
    actors = [ActorPlacement(a[1], a[2], h) for (a, h) in zip(setup.xy, pose.headings)]
    main_region && (grid = main_region_only(grid, pose.iy, pose.ix))   # display only: hide isolated feasible cells
    p_world = build_world_view(mesh, actors, pose.drone_pos, pose.yaw)
    p_fpv = build_fpv_view(mesh, actors, pose.drone_pos, pose.yaw, pose.uv, assign)

    panels = Any[p_world, p_fpv]
    # Composition Gaussian of each actor in the image (gauss_actors: the actors to
    # draw, default all).
    gauss_panel && push!(panels, gaussian_panel(pose, assign,
        gauss_actors === nothing ? collect(eachindex(pose.uv)) : gauss_actors))

    # Drone heatmap, Drone Y on the horizontal axis and Drone X on the vertical one
    # (heat_panel = false leaves it out).
    if heat_panel
    hxs, hys, hgrid = pad_to_heat_lims(DRONE_XS, DRONE_YS, grid)
    p_heat = heatmap(hys, hxs, permutedims(hgrid), c=:jet, clims=clims, title=heat_title, titlefontsize=10,
        xlabel="Drone Y (m)", ylabel="Drone X (m)", aspect_ratio=:equal,
        xlims=HEAT_LIMS, ylims=HEAT_LIMS, xticks=HEAT_TICKS, yticks=HEAT_TICKS, framestyle=:box, left_margin=12Plots.mm)
    scatter!(p_heat, [pose.drone_pos[2]], [pose.drone_pos[1]], shape=:rect, ms=8, mc=:white, msc=:black, label="")
    quiver!(p_heat, [pose.drone_pos[2]], [pose.drone_pos[1]], quiver=([0.9 * sin(pose.yaw)], [0.9 * cos(pose.yaw)]), color=:white, lw=2.5)
    for (i, a) in enumerate(actors)
        scatter!(p_heat, [a.y], [a.x], shape=:circle, ms=7, mc=:white, msc=:black, label="")
        annotate!(p_heat, a.y + 0.6, a.x + 0.6, text("A$i", :black, :left, 8))
    end
    push!(panels, p_heat)
    end

    # The per-actor summary (`parts`) is printed to the console only, not drawn in the image.
    # actor_panel = false leaves out the actor-position heatmap.
    actor_panel && push!(panels, actor_positions_panel(mesh, setup, pose, actors, assign; plain_ppa=plain_ppa))
    p_combined = plot(panels..., layout=(1, length(panels)), size=(length(panels) <= 3 ? 750 * length(panels) : 600 * length(panels), 660),
        plot_title=title, plot_titlefontsize=11, plot_titlevspan=0.1, right_margin=10Plots.mm)

    mkpath(dirname(out_file))
    savefig(p_combined, out_file)
    d = pose.drone_pos
    println("✓ Saved → $out_file")
    println("    drone=($(round(d[1], digits=2)), $(round(d[2], digits=2)), $(d[3]))  yaw=$(round(rad2deg(pose.yaw), digits=1))°  " *
            join(parts, "  "))
end

# Per-actor summary line (printed to the console only, not drawn in the figures).
actor_summary(i, where_, pose, score) =
    "A$i: $where_, PPA=$(round(score, digits=4)) (plain $(round(pose.ppa[i], digits=4)))"

# Summary of every actor's placement and PPA for the best pose of an experiment.
function placement_parts(best)
    map(eachindex(best.assign)) do i
        k = best.assign[i]
        where_ = k == 0 ? "off (nearest point $(round(best.errs[i], digits=3)))" :
                 "$(POWER_POINTS[k].name), d=$(round(best.errs[i], digits=3))"
        actor_summary(i, where_, best.pose, best.scores[i])
    end
end
