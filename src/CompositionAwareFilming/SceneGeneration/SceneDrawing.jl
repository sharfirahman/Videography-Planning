# SceneDrawing.jl
# World View (3D) and FPV camera panels for a set of actors and a drone pose.
# Used by scene generation (this folder) and the experiment figures
# (../ViewPlanningCore.jl). Drawing only: no view reward.

ENV["GKSwstype"] = "100"

include(joinpath(@__DIR__, "CameraModel.jl"))

using Plots

part_color(name::Symbol) = name == :Head_face ? :orange :
                           name == :Body_face ? :royalblue :
                           name == :Feet_face ? :seagreen : :crimson

# ── World View (3D) ───────────────────────────────────────────────────────────
function draw_quadcopter3d!(p, drone_pos::Vector{Float64}, drone_yaw::Float64; arm_length=0.3, prop_radius=0.15)
    x, y, z = drone_pos
    scatter!(p, [x], [y], [z], markersize=8, color=:darkred,
        markerstrokewidth=2, markerstrokecolor=:black, label="")
    for (i, arm_offset) in enumerate([π / 4, 3π / 4, 5π / 4, 7π / 4])
        angle = drone_yaw + arm_offset
        arm_x = x + arm_length * cos(angle)
        arm_y = y + arm_length * sin(angle)
        plot!(p, [x, arm_x], [y, arm_y], [z, z], color=:black, linewidth=3, label="")
        scatter!(p, [arm_x], [arm_y], [z], markersize=4, color=:gray,
            markerstrokewidth=1, markerstrokecolor=:black, label="")
        prop_θ = range(0, 2π; length=20)
        prop_x = arm_x .+ prop_radius .* cos.(prop_θ) .* cos(angle) .- prop_radius .* sin.(prop_θ) .* sin(angle)
        prop_y = arm_y .+ prop_radius .* cos.(prop_θ) .* sin(angle) .+ prop_radius .* sin.(prop_θ) .* cos(angle)
        plot!(p, prop_x, prop_y, fill(z + 0.05, length(prop_θ)),
            color=(i % 2 == 0 ? :red : :blue), linewidth=2, alpha=0.6, label="")
    end
    cam_x = x + 0.15 * cos(drone_yaw)
    cam_y = y + 0.15 * sin(drone_yaw)
    plot!(p, [x, cam_x], [y, cam_y], [z, z - 0.1], color=:lime, linewidth=3, label="")
    scatter!(p, [cam_x], [cam_y], [z - 0.1], markersize=3, color=:lime, marker=:square, label="")
end

function draw_actor_3d!(p, mesh::TriMeshStruct, x::Float64, y::Float64, z::Float64, heading::Float64)
    world_verts = ActorMeshTriangulated.actor_world_vertices(mesh, x, y, z, heading)
    for face in mesh.faces
        corners = [world_verts[idx] for idx in face.corner_indices]
        xs_f = [c[1] for c in corners]
        push!(xs_f, xs_f[1])
        ys_f = [c[2] for c in corners]
        push!(ys_f, ys_f[1])
        zs_f = [c[3] for c in corners]
        push!(zs_f, zs_f[1])
        plot!(p, xs_f, ys_f, zs_f, color=part_color(face.name), linewidth=2.0, label="")
    end
    arrow_len = 0.8
    plot!(p, [x, x + arrow_len * cos(heading)], [y, y + arrow_len * sin(heading)], [z, z],
        color=:green, linewidth=4, arrow=true, label="")
end

function fov_frustum_corners(drone_pos::Vector{Float64}, drone_yaw::Float64, depth::Float64)
    f = FOCAL_LENGTH
    corners = Vector{Float64}[]
    for (su, sv) in [(-1, -1), (1, -1), (1, 1), (-1, 1)]
        s = sv * IMG.h * depth / f
        bx = depth * cos(TILT) - s * sin(TILT)
        by = su * IMG.w * depth / f
        dz = depth * sin(TILT) + s * cos(TILT)
        dx = bx * cos(drone_yaw) - by * sin(drone_yaw)
        dy = bx * sin(drone_yaw) + by * cos(drone_yaw)
        push!(corners, [drone_pos[1] + dx, drone_pos[2] + dy, drone_pos[3] + dz])
    end
    return corners
end

function draw_fov_frustum!(p, drone_pos::Vector{Float64}, drone_yaw::Float64; depth::Float64=2.0)
    corners = fov_frustum_corners(drone_pos, drone_yaw, depth)
    for c in corners
        plot!(p, [drone_pos[1], c[1]], [drone_pos[2], c[2]], [drone_pos[3], c[3]],
            color=:gray, linewidth=1, alpha=0.6, label="")
    end
    xs_f = [c[1] for c in corners]
    push!(xs_f, xs_f[1])
    ys_f = [c[2] for c in corners]
    push!(ys_f, ys_f[1])
    zs_f = [c[3] for c in corners]
    push!(zs_f, zs_f[1])
    plot!(p, xs_f, ys_f, zs_f, color=:gray, linewidth=1, alpha=0.6, label="")
end

function build_world_view(mesh::TriMeshStruct, actors::Vector{ActorPlacement},
    drone_pos::Vector{Float64}, drone_yaw::Float64)
    p_world = plot(
        xlabel="X (m)", ylabel="Y (m)", zlabel="Z (m)", title="World View",
        legend=false, camera=(30, 45), aspect_ratio=:equal,
        # 1 m margin so the FOV cone is not clipped when the drone is at the grid edge
        xlims=(-ROOM_HALF - 1.0, ROOM_HALF + 1.0), ylims=(-ROOM_HALF - 1.0, ROOM_HALF + 1.0), zlims=(0.0, 5.0),
        background_color=:white
    )
    for a in actors
        draw_actor_3d!(p_world, mesh, a.x, a.y, 0.0, a.heading)
    end
    draw_quadcopter3d!(p_world, drone_pos, drone_yaw)
    draw_fov_frustum!(p_world, drone_pos, drone_yaw)
    return p_world
end

# ── FPV Camera ────────────────────────────────────────────────────────────────
function draw_ground_grid!(p, drone_pos::Vector{Float64}, drone_yaw::Float64; grid_range=-8:2:8)
    for gx in grid_range
        pa = project_or_nothing([Float64(gx), Float64(first(grid_range)), 0.0], drone_pos, drone_yaw)
        pb = project_or_nothing([Float64(gx), Float64(last(grid_range)), 0.0], drone_pos, drone_yaw)
        (pa === nothing || pb === nothing) || plot!(p, [pa[1], pb[1]], [pa[2], pb[2]], color=:gray40, linewidth=0.8, alpha=0.5, label="")
    end
    for gy in grid_range
        pa = project_or_nothing([Float64(first(grid_range)), Float64(gy), 0.0], drone_pos, drone_yaw)
        pb = project_or_nothing([Float64(last(grid_range)), Float64(gy), 0.0], drone_pos, drone_yaw)
        (pa === nothing || pb === nothing) || plot!(p, [pa[1], pb[1]], [pa[2], pb[2]], color=:gray40, linewidth=0.8, alpha=0.5, label="")
    end
end

function draw_fpv_actor!(p, mesh::TriMeshStruct, a::ActorPlacement, drone_pos::Vector{Float64}, drone_yaw::Float64)
    world_verts = ActorMeshTriangulated.actor_world_vertices(mesh, a.x, a.y, 0.0, a.heading)
    # Opaque faces: draw back to front (painter's algorithm, mean corner depth).
    depth(face) = sum(project_point(world_verts[idx], drone_pos, drone_yaw)[3] for idx in face.corner_indices)
    for face in sort(mesh.faces, by=depth, rev=true)
        proj = [project_or_nothing(world_verts[idx], drone_pos, drone_yaw) for idx in face.corner_indices]
        any(pt -> pt === nothing, proj) && continue
        plot!(p, Shape([pt[1] for pt in proj], [pt[2] for pt in proj]), fillalpha=1.0,
            fillcolor=part_color(face.name), linecolor=:black, linewidth=0.5, label="")
    end
end

# Thirds grid and power points (all drawn the same); each actor's center is
# marked and labeled A1, A2, ... `assign` is accepted for the callers but not drawn.
function draw_thirds_and_centers!(p, uv, assign)
    W, H = IMG.w, IMG.h
    for uu in (2W / 3, 4W / 3)
        plot!(p, [uu, uu], [0, 2H], color=:gray50, linestyle=:dash, linewidth=1, label="")
    end
    for vv in (2H / 3, 4H / 3)
        plot!(p, [0, 2W], [vv, vv], color=:gray50, linestyle=:dash, linewidth=1, label="")
    end
    for (k, pp) in enumerate(POWER_POINTS)
        scatter!(p, [pp.u], [pp.v], shape=:circle, ms=5, mc=:white, msc=:black, label="")
    end
    for (i, (u, v)) in enumerate(uv)
        scatter!(p, [u], [v], shape=:xcross, ms=6, mc=:black, label="")
        annotate!(p, u, v + 0.07, text("A$i", :black, :center, 8))   # label below the center (+v down)
    end
end

function build_fpv_view(mesh::TriMeshStruct, actors::Vector{ActorPlacement},
    drone_pos::Vector{Float64}, drone_yaw::Float64, uv, assign)
    p_fpv = plot(title="FPV Camera (16:9)", legend=false,
        xlims=(0, 2IMG.w), ylims=(0, 2IMG.h), yflip=true, aspect_ratio=:equal,   # origin top-left, +v down
        grid=false, ticks=false, framestyle=:box)
    draw_ground_grid!(p_fpv, drone_pos, drone_yaw)
    # Farthest actor first, so nearer actors cover it.
    for a in sort(actors, by=a -> actor_center_uv(mesh, a.x, a.y, 0.0, drone_pos, drone_yaw)[3], rev=true)
        draw_fpv_actor!(p_fpv, mesh, a, drone_pos, drone_yaw)
    end
    draw_thirds_and_centers!(p_fpv, uv, assign)
    tilt_deg = round(Int, TILT * 180 / π)
    annotate!(p_fpv, 0.02, 2IMG.h - 0.06, text("ALT  $(round(drone_pos[3], digits=1))m", :left, :lime, 7))
    annotate!(p_fpv, 0.02, 2IMG.h - 0.12, text("TILT $(tilt_deg)°", :left, :dodgerblue, 7))
    annotate!(p_fpv, 2IMG.w - 0.02, 0.04, text("● REC", :right, :red, 8))
    return p_fpv
end
