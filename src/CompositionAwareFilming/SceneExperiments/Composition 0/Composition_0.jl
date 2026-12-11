# Composition 0 on every scene: A1's center on the Bottom-Right power point,
# filmed from the front; A2's center on its nearest power point (d ≤ 0.1); any
# other actors ignored; actor 1 has priority (composition_0 in
# Compositional_preferences_FPV.jl).
#   include("src/CompositionAwareFilming/SceneExperiments/Composition 0/Composition_0.jl")
# Each scene's figure (World View, FPV) is saved in this folder as Scene_<k>.png
# (no figure when no drone pose meets the preferences). A summary of all scenes
# is printed at the end.

include(joinpath(@__DIR__, "..", "..", "Compositional_preferences_FPV.jl"))

scenes = 1:9         # the k of SceneGeneration/Scene_<k>.jl to run
composition = composition_0
ppa_model = :smooth  # :smooth (ours) or :original (baseline PPA)

results = Dict(k => plan_scene(k, composition; ppa_model=ppa_model, file=joinpath(@__DIR__, "Scene_$k.png"))
               for k in scenes)

println("\nComposition 0 summary")
for k in scenes
    b = results[k]
    println("  Scene $k: ", b.pose === nothing ? "no drone pose meets the preferences" :
        "drone $(round.(b.pose.drone_pos, digits=2)), view reward $(round(b.objective, digits=3)) → Scene_$k.png")
end
