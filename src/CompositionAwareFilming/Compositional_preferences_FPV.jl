# Compositional_preferences_FPV.jl
# The compositional preferences an experiment can pick. Each composition is a
# function of the number of actors n in the scene and returns
#   (name, prefs, priority)
# with one preference per actor (A1, A2, ..., An) and whether actor 1 is the
# priority actor (no other actor may occlude actor 1's power point).
#
# The experiments are SceneExperiments/Experiment_<k>.jl: each picks a scene of
# SceneGeneration/ and one of these compositions and calls plan_scene. To add a
# composition, write another function below. The preference types are
# documented in ScenePlanner.jl:
#   on_point(:BR)                  center on that power point (:BL, :BR, :TL, :TR)
#   near_point()                   center on its nearest power point
#   near_point(among=[:BL, :BR])   ... nearest among these points only
#   in_region(:BR)                 center inside that quadrant of the image
#   off_points()                   center away from every power point
#   anywhere()                     no placement rule, but in frame
#   ignore()                       the actor does not matter (may be out of frame,
#                                  not in the view reward)
# Keywords:
#   anchor=:head                   place the head instead of the body center
#   face=:front / :back / :left / :right   side of the actor the drone films (default: any)
#   tol=0.05                       on_point / near_point: max image distance to the point
#   full_frame=false               actor only needs to be partly visible (default: fully in frame)
#
# (The earlier version of this file, which drew one example frame per
# preference, is in src/MPC_archive/Compositional_preferences_FPV_old.jl.)

include(joinpath(@__DIR__, "ScenePlanner.jl"))

# Preferences for actors 1..n: the given ones first, every remaining actor ignored.
function with_rest_ignored(n::Int, given::Vector{ActorPreference})
    length(given) <= n || error("composition needs at least $(length(given)) actors; the scene has $n")
    return [given; fill(ignore(), n - length(given))]
end

# Same, with preferences given for chosen actors: Dict(actor index => preference).
function with_rest_ignored(n::Int, given::Dict{Int,ActorPreference})
    all(1 <= i <= n for i in keys(given)) || error("composition names actors $(sort(collect(keys(given)))); the scene has $n")
    return [get(given, i, ignore()) for i in 1:n]
end

# Composition 0: A1's center on BR filmed from the front, A2's center on its
# nearest power point; actor 1 has priority. (The original example.)
composition_0(n::Int) = (name="A1 on BR (front), A2 on nearest point",
    prefs=with_rest_ignored(n, [on_point(:BR; face=:front), near_point(tol=0.1)]), priority=true)

# Composition 1: actor 1 has priority and its center is on the Top-Left power
# point, filmed from the front; the other actors do not matter.
composition_1(n::Int) = (name="A1 priority on TL (front), others ignored",
    prefs=with_rest_ignored(n, [on_point(:TL; face=:front), anywhere()]), priority=true)

# Composition 2: no priority actor; actors 1 and 2 fully in frame, the other
# actors do not matter.
composition_2(n::Int) = (name="No priority, A1 and A2 in frame, others ignored",
    prefs=with_rest_ignored(n, [anywhere(), anywhere()]), priority=false)

# Composition 3: A1's head on the Bottom-Right power point, A2's head in the
# top-left quadrant; actor 1 has priority.
composition_3(n::Int) = (name="A1 head on BR, A2 head in TL quadrant",
    prefs=with_rest_ignored(n, [on_point(:BR; anchor=:head), in_region(:TL; anchor=:head)]), priority=true)

# Composition 4: A1's center on Bottom-Left, actor `partner`'s center on
# Top-Right; the other actors do not matter; actor 1 has priority.
composition_4(n::Int; partner::Int=2) = (name="A1 on BL, A$partner on TR, others ignored",
    prefs=with_rest_ignored(n, Dict(1 => on_point(:BL), partner => on_point(:TR))), priority=true)

# Composition 5: A1's center on the Bottom-Right power point, filmed from the
# front; A2 anywhere in frame (fully visible); the other actors do not matter;
# actor 1 has priority.
composition_5(n::Int) = (name="A1 on BR (front), A2 anywhere in frame, others ignored",
    prefs=with_rest_ignored(n, [on_point(:BR; face=:front), anywhere()]), priority=true)
