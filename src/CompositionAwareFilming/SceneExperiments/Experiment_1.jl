# Experiment 1: actor 1 has priority, on Top-Left, filmed from the front; others ignored.
# Pick a scene of SceneGeneration/ (Scene_<k>.jl, 1–9) and a composition of
# Compositional_preferences_FPV.jl, then include this file:
#   include("src/CompositionAwareFilming/SceneExperiments/Experiment_1.jl")
# The figure (World View, FPV) is saved to
# SceneExperiments/Experiment_1.png.

include(joinpath(@__DIR__, "..", "Compositional_preferences_FPV.jl"))

scene = 7
composition = composition_1
ppa_model = :smooth  # :smooth (ours) or :original (baseline PPA)

plan_scene(scene, composition; ppa_model=ppa_model, file="Experiment_1.png")
