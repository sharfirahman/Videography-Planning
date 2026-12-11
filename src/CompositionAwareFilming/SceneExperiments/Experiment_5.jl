# Experiment 5: actor 1 on Bottom-Right, filmed from the front; actor 2 anywhere
# in frame; actor 1 has priority (composition_5), in scene 1.
# Pick a scene of SceneGeneration/ (Scene_<k>.jl, 1–9) and a composition of
# Compositional_preferences_FPV.jl, then include this file:
#   include("src/CompositionAwareFilming/SceneExperiments/Experiment_5.jl")
# The figure (World View, FPV) is saved to
# SceneExperiments/Experiment_5.png.

include(joinpath(@__DIR__, "..", "Compositional_preferences_FPV.jl"))

scene = 2
composition = composition_5
ppa_model = :smooth  # :smooth (ours) or :original (baseline PPA)

plan_scene(scene, composition; ppa_model=ppa_model, file="Experiment_5.png")
